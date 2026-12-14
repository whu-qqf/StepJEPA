"""Experimental supported G1-29 rig only. The shadow package excludes this module."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess
import threading
import time

import numpy as np
import torch

from .control import to_sdk
from .g1 import DT, Head, Inference, Q0, SDK_NAMES, rotation
from .joystick import Sticks
from .orin_shadow import Samples, NotReady, stamp
from .sdk2_state import Reader
from .stand import BUNDLE as STAND_BUNDLE
from .velocity import VelocityEstimator

BIN = Path("outputs/rig")
FIELDS = ("lo", "hi", "kp", "kd", "rate", "error", "speed", "effort")
GLOBAL = ("tilt", "gyro", "temp", "settle", "duration")
PHASES = ("wait", "align", "hold", "policy", "stand")
WARMUP = 40
VELOCITY_SHA256 = "60600fba9b0bfe4f8b8ffdf9ca9de9f2016e82c135744804b737e77031b70c92"


class RigVelocity(VelocityEstimator):
    """One pelvis-COM GRU per rig session. No cold restart during control."""

    def __init__(self, path):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != VELOCITY_SHA256:
            raise ValueError("Expected the bundled StepJEPA velocity.pt")
        self.rest = []
        super().__init__(io.BytesIO(data))

    def reset(self):
        super().reset()
        self.frames = 0
        self.rest.clear()

    def step(self, x, stamp):
        # Same cadence window as sdk2_state.check_rest. Never let the base
        # estimator silently reset and supply a cold prediction on a gap.
        if self.last is not None and not 0.010 <= stamp - self.last <= 1.75 * DT:
            raise NotReady("Irregular GRU LowState sampling interval")
        velocity = super().step(x, stamp)
        if self.frames < WARMUP:
            residual = np.linalg.norm(x[6:9] + 9.81 * x[3:6])
            self.rest.append((residual, np.linalg.norm(velocity)))
        self.frames += 1
        return velocity

    def begin_session(self):
        if self.frames < WARMUP:
            raise ValueError("Incomplete GRU preflight")
        residual, speed = np.asarray(self.rest).T
        p95 = np.percentile(speed[WARMUP // 2 :], 95)
        if np.median(residual) > 1.0 or p95 > 0.10:
            raise ValueError(
                f"GRU rest check failed (specific force residual {np.median(residual):.3f} m/s^2, "
                f"speed P95 {p95:.4f} m/s). Check IMU axes, units and velocity"
            )
        print(f"GRU rest speed P95 {p95:.4f} m/s", flush=True)
        # Starting the native helper can interrupt the 50 Hz stream. Rebuild
        # history during WAIT/ALIGN/HOLD, well before the first policy request.
        self.reset()


def template():
    return dict(
        unit_id=None,
        machine=None,
        **dict.fromkeys(GLOBAL),
        joints={name: dict.fromkeys(FIELDS) for name in SDK_NAMES},
    )


def profile(data, unit_id, *, allow_policy=False, with_stand=False):
    if with_stand and not allow_policy:
        raise ValueError("Active stand requires explicit policy permission")
    if not unit_id or data["unit_id"] != unit_id or set(data) != set(template()):
        raise ValueError("Profile fields or unit identity mismatch")
    if type(data["machine"]) is not int or not 1 <= data["machine"] <= 255:
        raise ValueError("Expected measured mode_machine")
    if set(data["joints"]) != set(SDK_NAMES):
        raise ValueError("Expected all 29 PR joint names exactly once")
    rows = []
    for name in SDK_NAMES:
        joint = data["joints"][name]
        if set(joint) != set(FIELDS):
            raise ValueError(f"Unexpected profile fields for {name}")
        rows.append([joint[key] for key in FIELDS])
    limits = np.array(rows, dtype=np.float32)
    global_values = [data[key] for key in GLOBAL]
    for value in global_values + [v for row in rows for v in row]:
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError("Each profile field needs a finite measured number")
    if not np.isfinite(limits).all() or (limits[:, 2:] <= 0).any():
        raise ValueError("Invalid joint gains or limits")
    nominal = to_sdk(Q0)
    if (nominal <= limits[:, 0]).any() or (nominal >= limits[:, 1]).any():
        raise ValueError("Nominal posture outside rig envelope")
    values = [
        data["machine"],
        2 if with_stand else int(allow_policy),
        *global_values,
        *np.column_stack((limits, nominal)).flatten(),
    ]
    wire = ("G1PR1 " + " ".join(format(float(x), ".9g") for x in values)).encode()
    # The native guard independently checks the complete profile before DDS init.
    return wire, limits[:, :2].copy()


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


class Responder:
    """One request per policy tick. Never reuse stale actions on sensor errors."""

    def __init__(self, model, limits, handoff=None, estimator=None):
        self.estimator = estimator
        self.handoff = handoff
        self.model = model
        self.limits = limits
        self.seq = 0
        self.phase = None
        self.clipped = 0

    def answer(self, request, sample):
        magic, seq, phase, *axes = request.split()
        seq, phase = int(seq), int(phase)
        if magic != "REQ" or seq != self.seq + 1 or not 0 <= phase < len(PHASES):
            raise ValueError("Bad policy request")
        switching = self.handoff is not None and {phase, self.phase} == {3, 4}
        if phase == 4 and self.handoff is None:
            raise ValueError("Stand policy unavailable")
        if self.handoff is not None and phase == 3 and self.phase not in (3, 4):
            raise ValueError("Active stand must precede walking")
        if len(axes) != 3 or (
            not switching and self.phase is not None and phase < self.phase
        ):
            raise ValueError("Invalid controls or phase")
        self.seq = seq
        command = Sticks(*map(float, axes)).command()
        if phase != self.phase:
            label = "returning to stand" if switching and phase == 4 else PHASES[phase]
            print(f"Rig state {label}", flush=True)
            if not switching:
                self.model.reset()
                if self.handoff is not None:
                    self.handoff.reset()
            self.phase = phase
        depth, state, exposure, _ = sample
        if np.shape(state.linear) != (3,) or not np.isfinite(state.linear).all():
            raise ValueError("Invalid body velocity")
        reply = f"OK {seq}"
        if phase in (3, 4):
            if self.estimator is not None and self.estimator.frames < WARMUP:
                raise ValueError("GRU history not ready for policy control")
            if self.handoff is not None:
                raw = to_sdk(
                    self.handoff.target(self.model, sample, command, walk=phase == 3)
                )
            else:
                out = self.model.propose(depth, state, command, exposure)
                if out["action"].shape != (29,) or any(
                    not np.isfinite(x).all() for x in out.values()
                ):
                    raise ValueError("Invalid policy output")
                raw = to_sdk(Q0 + 0.25 * out["action"])
                # A failed send terminates this session and its history.
                self.model.commit(out["action"])
            target = np.clip(raw, *self.limits.T)
            self.clipped += int(np.count_nonzero(raw != target))
            reply += " " + " ".join(format(float(v), ".9g") for v in target)
        return reply.encode()


def serve(interface, wire, responder, observe):
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        fd = child.fileno()
        proc = subprocess.Popen(
            [str(BIN / "stepjepa_motion"), "--supported-rig", interface, str(fd)],
            pass_fds=(fd,),
            stdin=subprocess.DEVNULL,
        )
        child.close()
        try:
            parent.settimeout(8)
            parent.sendall(wire)
            while True:
                request = parent.recv(256)
                if not request:
                    raise RuntimeError(
                        f"Rig helper exited with code {proc.wait(timeout=2)}"
                    )
                parent.sendall(responder.answer(request.decode("ascii"), observe()))
        finally:
            parent.close()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            responder.model.reset()
            print(
                f"Session ended, clipped joint targets {responder.clipped}", flush=True
            )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    sub.add_parser("template", help="Print blank JSON without ROS, DDS or hardware")
    run = sub.add_parser(
        "supported-rig", help="Can energize motors. Requires an independent support rig"
    )
    run.add_argument("--interface", required=True)
    run.add_argument("--unit-id", required=True)
    run.add_argument("--profile", type=Path, required=True)
    run.add_argument("--head", type=Path, required=True)
    run.add_argument(
        "--allow-policy",
        action="store_true",
        help="Enable the additional policy transition. Default ends at posture hold.",
    )
    source = run.add_mutually_exclusive_group()
    source.add_argument(
        "--bundled-stand",
        dest="stand_dir",
        action="store_const",
        const=STAND_BUNDLE,
        help="Use the packaged Hiking stand policy. Requires --allow-policy.",
    )
    source.add_argument(
        "--stand-dir",
        type=Path,
        help="Optional verified stand_onboard directory. Requires --allow-policy.",
    )
    run.add_argument("--depth", default="/camera/camera/depth/image_rect_raw")
    run.add_argument("--info", default="/camera/camera/depth/camera_info")
    velocity = run.add_mutually_exclusive_group()
    velocity.add_argument(
        "--odom", default="/odom", help="External pelvis velocity (default /odom)"
    )
    velocity.add_argument(
        "--velocity-model",
        type=Path,
        help="Experimental LowState-only GRU, requires bundled deploy/velocity.pt and SJ2",
    )
    run.add_argument("--pelvis-frame", help="Odometry child frame (default pelvis)")
    run.add_argument(
        "--confirm-supported-and-exclusive", action="store_true", required=True
    )
    args = parser.parse_args(argv)
    if args.operation == "supported-rig":
        if args.velocity_model is not None:
            if args.pelvis_frame is not None:
                parser.error("--pelvis-frame applies to external odometry only")
            args.odom = None
        elif args.pelvis_frame is None:
            args.pelvis_frame = "pelvis"
    return args


def main():
    args = parse_args()
    if args.operation == "template":
        print(json.dumps(template(), indent=2))
        return
    cfg = json.loads(args.profile.read_text(), object_pairs_hook=unique_fields)
    wire, limits = profile(
        cfg,
        args.unit_id,
        allow_policy=args.allow_policy,
        with_stand=args.stand_dir is not None,
    )
    handoff = None
    if args.stand_dir is not None:
        from .stand import Handoff, Stand

        handoff = Handoff(Stand(args.stand_dir))
    calibration = json.loads(args.head.read_text(), object_pairs_hook=unique_fields)
    head = Head(calibration["xyz"], calibration["wxyz"])
    rotation(head.wxyz)
    if np.shape(head.xyz) != (3,) or not np.isfinite(head.xyz).all():
        raise ValueError("Invalid measured extrinsics")
    if args.interface == "lo" or not (BIN / "stepjepa_motion").is_file():
        raise ValueError("Expected a rig interface and an opt-in native build")

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo

    torch.set_num_threads(1)
    estimator = (
        RigVelocity(args.velocity_model) if args.velocity_model is not None else None
    )
    if estimator is not None:
        print(
            "Experimental GRU pelvis COM velocity from SJ2, no odometry fallback",
            flush=True,
        )
    else:
        print(
            f"Pelvis origin velocity from {args.odom} ({args.pelvis_frame})", flush=True
        )
    policy = Inference("cuda:0", 0, head)
    samples = Samples()
    rclpy.init(args=[])
    node = rclpy.create_node("stepjepa_supported_rig")
    node.create_subscription(
        CameraInfo, args.info, samples.calibrate, qos_profile_sensor_data
    )
    node.create_subscription(
        Image,
        args.depth,
        lambda msg: samples.append(samples.images, stamp(msg), msg),
        qos_profile_sensor_data,
    )
    if estimator is None:
        from nav_msgs.msg import Odometry

        node.create_subscription(
            Odometry,
            args.odom,
            lambda msg: samples.append(samples.odometry, stamp(msg), msg),
            qos_profile_sensor_data,
        )
    executor = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    executor.start()

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    def feedback(age, msg):
        if msg.mode_machine != cfg["machine"]:
            raise ValueError("Feedback mode_machine differs from profile")
        samples.append(samples.joints, now() - age, msg)

    try:
        if node.get_parameter("use_sim_time").value:
            raise ValueError("Expected live system clock")
        with Reader(args.interface, feedback, BIN / "stepjepa_state") as reader:

            def observe():
                reader.check()
                if not executor.is_alive() or not node.context.ok():
                    raise RuntimeError("Lost ROS 2 subscriptions")
                return samples.aligned(now(), False, args.pelvis_frame, estimator)

            # Warm up CUDA before creating any publisher. Never retry after handoff.
            deadline = time.monotonic() + 20
            consecutive = 0
            reason = "warming up"
            while consecutive < WARMUP:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"No stable observation and inference stream ({reason})"
                    )
                started = time.monotonic()
                try:
                    depth, state, exposure, _ = observe()
                    if estimator is not None and (
                        np.max(np.abs(state.dq)) > 0.3
                        or np.linalg.norm(state.angular) > 0.15
                    ):
                        raise NotReady("Motion during GRU preflight")
                    if handoff is not None:
                        handoff.target(
                            policy, (depth, state, exposure, 0), (0, 0, 0), walk=False
                        )
                    else:
                        out = policy.step(depth, state, (0, 0, 0), exposure)
                        if any(not np.isfinite(x).all() for x in out.values()):
                            raise ValueError("Nonfinite warm-up")
                    if time.monotonic() - started >= DT:
                        raise NotReady("Slow warm-up step")
                    consecutive += 1
                except NotReady as exc:
                    reason = str(exc)
                    consecutive = 0
                    policy.reset()
                    if estimator is not None:
                        estimator.reset()
                    if handoff is not None:
                        handoff.reset()
                time.sleep(max(0, started + DT - time.monotonic()))
            if estimator is not None:
                estimator.begin_session()
            policy.reset()
            print(
                "Supported rig, dual policy"
                if handoff is not None
                else "Supported rig, StepJEPA only"
                if args.allow_policy
                else "Supported rig, posture only",
                flush=True,
            )
            serve(
                args.interface,
                wire,
                Responder(policy, limits, handoff, estimator),
                observe,
            )
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        executor.join(timeout=2)
        node.destroy_node()


if __name__ == "__main__":
    main()
