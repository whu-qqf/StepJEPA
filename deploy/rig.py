"""Experimental supported G1-29 rig only. The shadow package excludes this module."""

import argparse
from collections import deque
from contextlib import nullcontext
import hashlib
import io
import json
import math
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
from .rig_trace import RigTrace
from .sdk2_state import Reader
from .shared_sensors import SharedSamples, SharedSensorsReader, start_sensor_bridge
from .stand import BUNDLE as STAND_BUNDLE, DEFAULT as STAND_DEFAULT
from .velocity import VelocityEstimator

BIN = Path("outputs/rig")
FIELDS = ("lo", "hi", "kp", "kd", "rate", "error", "speed", "effort")
GLOBAL = ("tilt", "gyro", "temp", "settle", "duration")
PHASES = ("wait", "align", "hold", "policy", "stand")
WARMUP = 40
STAND_SETTLE = 25
OBSERVATION_RETRY = 0.030
VELOCITY_SHA256 = "60600fba9b0bfe4f8b8ffdf9ca9de9f2016e82c135744804b737e77031b70c92"


class RigVelocity(VelocityEstimator):
    """One pelvis-COM GRU per rig session. No cold restart during control."""

    def __init__(self, path):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != VELOCITY_SHA256:
            raise ValueError("Expected the bundled StepJEPA velocity.pt")
        super().__init__(io.BytesIO(data))

    def reset(self):
        super().reset()
        self.frames = 0
        self.stop_stand_check()

    def stop_stand_check(self):
        self.stand_skip = None
        self.stand_metrics = None
        self._stand_samples = deque(maxlen=WARMUP)

    def start_stand_check(self):
        self.stop_stand_check()
        self.stand_skip = STAND_SETTLE

    @property
    def walk_ready(self):
        m = self.stand_metrics
        return m is not None and m["residual_median"] <= 1.0 and m["speed_p95"] <= 0.10

    def step(self, x, stamp):
        # Never restart the estimator in the middle of a live session.
        if self.last is not None and not 0.010 <= stamp - self.last <= 1.75 * DT:
            raise NotReady("Irregular GRU LowState sampling interval")
        velocity = super().step(x, stamp)
        self.frames += 1
        if self.stand_skip is None:
            return velocity
        if self.stand_skip:
            self.stand_skip -= 1
            return velocity
        residual = np.linalg.norm(x[6:9] + 9.81 * x[3:6])
        self._stand_samples.append((residual, np.linalg.norm(velocity)))
        if len(self._stand_samples) == WARMUP:
            first, was_ready = self.stand_metrics is None, self.walk_ready
            residuals, speeds = np.asarray(self._stand_samples).T
            p50, p95 = np.percentile(speeds, [50, 95])
            self.stand_metrics = {
                "residual_median": float(np.median(residuals)),
                "speed_p50": float(p50),
                "speed_p95": float(p95),
                "speed_max": float(np.max(speeds)),
            }
            if first or was_ready != self.walk_ready:
                status = "ok" if self.walk_ready else "walking blocked"
                print(
                    f"GRU standing speed P50 {p50:.4f} m/s, P95 {p95:.4f} m/s, "
                    f"max {self.stand_metrics['speed_max']:.4f} m/s, specific-force "
                    f"residual {self.stand_metrics['residual_median']:.3f} m/s^2 ({status})",
                    flush=True,
                )
        return velocity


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
    if data["duration"] != 0 and not 5 <= data["duration"] <= 60:
        raise ValueError("duration must be 0 (no limit) or within 5..60 seconds")
    if not np.isfinite(limits).all() or (limits[:, 2:] <= 0).any():
        raise ValueError("Invalid joint gains or limits")
    # Instinct's stand export is entered from its own default crouch after
    # cold start. Keep single-policy StepJEPA on Q0, but align the dual-policy
    # HOLD posture to the stand model's expected initial posture.
    nominal = to_sdk(STAND_DEFAULT if with_stand else Q0)
    if (nominal <= limits[:, 0]).any() or (nominal >= limits[:, 1]).any():
        raise ValueError("Nominal posture outside rig envelope")
    values = [
        data["machine"],
        2 if with_stand else int(allow_policy),
        *global_values,
        *np.column_stack((limits, nominal)).flatten(),
    ]
    # A single policy needs matching native support for DROP notifications.
    version = "G1PR3 " if allow_policy and not with_stand else "G1PR2 "
    wire = (version + " ".join(format(float(x), ".9g") for x in values)).encode()
    # The native guard independently checks the complete profile before DDS init.
    return wire, limits[:, :2].copy()


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def foot_separation_x(q):
    """Left minus right sole-center x in pelvis axes, WYS angles in radians.

    Pinned G1-29 g1.xml chain from sole to pelvis. This is relative motion
    only, with no assumptions about floor contact, slip or odometry.
    """
    def pitch(x, z, angle):
        c, s = math.cos(angle), math.sin(angle)
        return c*x + s*z, -s*x + c*z

    def leg(side, sign):
        # Mirrored link translations, same joint-axis signs on both sides.
        tilt = 2 * math.atan2(.0873386, .996179)
        roll = q[17 + side]
        x, z = pitch(.035, -.035*math.cos(roll) - .017558, q[13 + side])
        y = .035*math.sin(roll) - sign*.000094445
        x, z = pitch(x, z - .30001, q[9 + side] + tilt)
        x, y, z = x - .078273, y + sign*.0021489, z - .17734
        yaw = q[6 + side]
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = c*x - s*y + .025001, s*x + c*y
        roll = q[3 + side]
        z = math.sin(roll)*y + math.cos(roll)*(z - .12412)
        x, z = pitch(x, z, -tilt)
        return pitch(x, z - .030465, q[side])[0]

    return leg(0, 1) - leg(1, -1)


class StartMonitor:
    """Advisory only. Count 50 Hz policy observations, never drive motor outputs."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = self.progress = self.slow = self.strain = 0
        self.status = "idle"

    def update(self, command, state, target):
        # Deliberately restrict this diagnostic to straight forward starts.
        vx, vy, wz = command
        if vx <= 0 or vy or wz:
            self.reset()
            return False
        if self.status in ("progress", "suspect"):
            return False
        dx = foot_separation_x(state.q)
        if self.frames == 0:
            self.baseline = dx
            self.status = "starting"
        self.frames += 1
        self.progress = self.progress + 1 if abs(dx - self.baseline) > .020 else 0
        if self.progress >= 3:
            self.status = "progress"
            return False
        # Clipped policy request (SDK order) vs observed angle (WYS), not
        # actuator tracking error. A velocity dip or one clip alone cannot fire.
        left = target[4] - state.q[13]
        right = target[10] - state.q[14]
        bilateral = min(left, right) > .30 or max(left, right) < -.30
        slow = vx >= .12 and abs(state.linear[0]) < .01
        self.slow = self.slow + 1 if slow else 0
        self.strain = self.strain + 1 if slow and bilateral else 0
        # Independent dwell counters for low speed and ankle demand. Only
        # diagnostic thresholds, not interlocks or estimates of contact.
        if self.frames >= 50 and self.slow >= 12 and self.strain >= 5 and not self.progress:
            self.status = "suspect"
            return True
        return False


class Responder:
    """One request per policy tick. Never reuse stale actions on sensor errors."""

    def __init__(self, model, limits, handoff=None, estimator=None, trace=None, *, zero_only=False):
        self.zero_only = zero_only
        self.trace = trace
        self.estimator = estimator
        self.handoff = handoff
        self.model = model
        self.limits = limits
        self.seq = 0
        self.phase = None
        self.clipped = 0
        self.last_command = None
        self.zero_log_step = None
        self.start_monitor = StartMonitor()
        self.last_raw = np.zeros(29, dtype=np.float32)
        self.before_raw = None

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
        dropped = len(axes) == 5 and axes[3] == "DROP"
        if dropped:
            if (self.handoff is not None or self.phase != 3 or phase != 3
                    or int(axes[4]) != self.seq or self.before_raw is None):
                raise ValueError("Invalid rejected policy sequence")
            axes = axes[:3]
        if len(axes) != 3 or (
            not switching and self.phase is not None and phase < self.phase
        ):
            raise ValueError("Invalid controls or phase")
        self.seq = seq
        command = np.asarray(Sticks(*map(float, axes)).command(), dtype=float)
        if self.zero_only:
            command.fill(0)
        if dropped:
            # Perception advanced on a real observation. Only the proposed
            # action was rejected, so retain the last accepted raw history.
            self.last_raw = self.before_raw
            self.model.commit(self.last_raw)
            self.start_monitor.reset()
        previous = self.last_command
        if previous is None or np.max(np.abs(command - previous)) > 1e-6:
            print(
                f"Policy command vx={command[0]:+.3f} vy={command[1]:+.3f} "
                f"wz={command[2]:+.3f}",
                flush=True,
            )
            if previous is not None and np.linalg.norm(previous) > 1e-6 and np.linalg.norm(command) < 1e-6:
                self.zero_log_step = 0
            elif np.linalg.norm(command) > 1e-6:
                self.zero_log_step = None
            self.last_command = command.copy()
        if phase != self.phase:
            label = "returning to stand" if switching and phase == 4 else PHASES[phase]
            print(f"Rig state {label}", flush=True)
            if self.estimator is not None:
                self.estimator.stop_stand_check()
            if not switching:
                self.model.reset()
                if self.handoff is not None:
                    self.handoff.reset()
            self.phase = phase
        depth, state, exposure, _ = sample
        if np.shape(state.linear) != (3,) or not np.isfinite(state.linear).all():
            raise ValueError("Invalid body velocity")
        targets = ""
        action = raw = target = None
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
                action = out["action"]
                raw = to_sdk(Q0 + 0.25 * action)
                self.before_raw, self.last_raw = self.last_raw, action.copy()
                self.model.commit(action)
            target = np.clip(raw, *self.limits.T)
            if self.handoff is None and self.start_monitor.update(command, state, target):
                print(f"Start warning seq={seq}: limited relative foot motion, near-zero vx "
                      "and sustained bilateral ankle demand", flush=True)
            self.clipped += int(np.count_nonzero(raw != target))
            targets = " " + " ".join(format(float(v), ".9g") for v in target)

        if self.trace is not None:
            self.trace.record(seq, phase, command, state, action, raw, target)
        if self.zero_log_step is not None:
            if self.zero_log_step % 10 == 0:
                action_norm = float(np.linalg.norm(action)) if action is not None else float("nan")
                print(
                    f"Zero recovery {self.zero_log_step * DT:.1f}s: "
                    f"v=({state.linear[0]:+.3f},{state.linear[1]:+.3f},{state.linear[2]:+.3f}) "
                    f"max|dq|={np.max(np.abs(state.dq)):.2f} |action|={action_norm:.2f}",
                    flush=True,
                )
            self.zero_log_step += 1
            if self.zero_log_step > 100:
                self.zero_log_step = None

        # Only the waiting phase can authorize the next manual walk request.
        # A return to STAND includes a braking interval and a policy cross-fade.
        waiting = phase == 4 and self.handoff is not None and self.handoff.weight == 0.0
        if waiting and self.estimator is not None and self.estimator.stand_skip is None:
            self.estimator.start_stand_check()
        ready = waiting and (self.estimator is None or self.estimator.walk_ready)
        return f"{'READY' if ready else 'OK'} {seq}{targets}".encode()


def fresh_observation(observe, timeout=OBSERVATION_RETRY):
    """Allow one or two camera ticks to catch up without using stale depth."""
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            return observe()
        except NotReady:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.001)


def serve(interface, wire, responder, observe):
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        fds = [child.fileno()]
        if responder.trace is not None:
            fds.append(responder.trace.buffer.fileno())
        proc = subprocess.Popen(
            [str(BIN / "stepjepa_motion"), "--supported-rig", interface, *map(str, fds)],
            pass_fds=tuple(fds),
            stdin=subprocess.DEVNULL,
        )
        child.close()
        try:
            parent.settimeout(8)
            parent.sendall(wire)
            while True:
                try:
                    request = parent.recv(256)
                except ConnectionResetError:
                    request = b""
                if not request:
                    code = proc.wait(timeout=2)
                    if code == 0:
                        return
                    raise RuntimeError(f"Rig helper exited with code {code}")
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
    run.add_argument("--trace", type=Path, help="New NPZ file for the last 15000 SDK writes")
    run.add_argument("--zero-only", action="store_true", help="Keep all StepJEPA velocity commands at zero")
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
    run.add_argument(
        "--no-bridge",
        action="store_true",
        help="Use legacy in-process ROS/SDK2 subscriptions instead of the sensor bridge",
    )
    velocity = run.add_mutually_exclusive_group()
    velocity.add_argument(
        "--odom", default="/odom", help="External pelvis velocity (default /odom)"
    )
    velocity.add_argument(
        "--velocity-model",
        type=Path,
        help="Experimental LowState-only GRU, requires bundled deploy/velocity.pt",
    )
    run.add_argument("--pelvis-frame", help="Odometry child frame (default pelvis)")
    run.add_argument(
        "--confirm-supported-and-exclusive", action="store_true", required=True
    )
    args = parser.parse_args(argv)
    if args.operation == "supported-rig":
        if args.zero_only and (not args.allow_policy or args.stand_dir is not None):
            parser.error("--zero-only requires --allow-policy without a stand policy")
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
    if cfg["duration"] == 0:
        print(
            "Session duration limit disabled (duration=0); stop with B or E-stop",
            flush=True,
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

    torch.set_num_threads(1)
    estimator = (
        RigVelocity(args.velocity_model) if args.velocity_model is not None else None
    )
    if estimator is not None:
        print(
            "Experimental GRU pelvis COM velocity (LowState only), no odometry fallback",
            flush=True,
        )
    else:
        print(
            f"Pelvis origin velocity from {args.odom} ({args.pelvis_frame})", flush=True
        )
    policy = Inference("cuda:0", 0, head)
    policy.warmup()
    bridge = reader = node = executor = samples = None
    rclpy_ready = False

    def run_observations(observe):
        # Warm up CUDA before creating any publisher. Never retry after handoff.
        deadline = time.monotonic() + 20
        consecutive = 0
        reason = "warming up"
        while consecutive < WARMUP:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"No stable observation and inference stream ({reason}). "
                    "Check that the RealSense depth/CameraInfo and the SDK2 state receiver."
                )
            started = time.monotonic()
            try:
                depth, state, exposure, _ = observe()
                if estimator is not None and (
                    np.max(np.abs(state.dq)) > 0.3
                    or np.linalg.norm(state.angular) > 0.15
                ):
                    raise NotReady("Motion during sensor preflight")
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
        policy.reset()
        if estimator is not None:
            # Starting the native helper can interrupt one 50 Hz sample. Clear
            # history without checking velocity; the stand window measures it
            # only after alignment and active standing have begun.
            estimator.reset()
        print(
            "Supported rig, dual policy"
            if handoff is not None
            else "Supported rig, StepJEPA only"
            if args.allow_policy
            else "Supported rig, posture only",
            flush=True,
        )
        if args.zero_only:
            print("Zero only: policy velocity commands locked at zero", flush=True)
        with RigTrace(args.trace) if args.trace else nullcontext() as trace:
            serve(
                args.interface,
                wire,
                Responder(policy, limits, handoff, estimator, trace, zero_only=args.zero_only),
                lambda: fresh_observation(observe),
            )

    try:
        if not args.no_bridge:
            bridge = start_sensor_bridge(
                depth_topic=args.depth,
                info_topic=args.info,
                lowstate_topic="",
                sdk2_interface=args.interface,
                sdk2_binary=BIN / "stepjepa_state",
                odom_topic=args.odom if estimator is None else "",
            )
            reader = SharedSensorsReader(bridge.path)
            samples = SharedSamples(reader, bridge, expected_machine=cfg["machine"])

            def observe():
                bridge.check()
                return samples.aligned(time.monotonic(), False, args.pelvis_frame, estimator)

            run_observations(observe)
        else:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CameraInfo, Image

            samples = Samples()
            rclpy.init(args=[])
            rclpy_ready = True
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

            if node.get_parameter("use_sim_time").value:
                raise ValueError("Expected live system clock")
            with Reader(args.interface, feedback, BIN / "stepjepa_state") as sdk2_reader:

                def legacy_observe():
                    sdk2_reader.check()
                    if not executor.is_alive() or not node.context.ok():
                        raise RuntimeError("Lost ROS 2 subscriptions")
                    return samples.aligned(now(), False, args.pelvis_frame, estimator)

                run_observations(legacy_observe)
    finally:
        if reader is not None:
            reader.close()
        if bridge is not None:
            bridge.close()
        if rclpy_ready:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()
        if executor is not None:
            executor.join(timeout=2)
        if node is not None:
            node.destroy_node()


if __name__ == "__main__":
    main()
