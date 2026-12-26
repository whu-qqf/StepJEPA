"""Read-only ROS 2 G1-29 shadow inference. No control publishers or mode changes."""

import argparse
from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
import threading
import time

import numpy as np
import torch

from .errors import NotReady
from .g1 import DT, Head, Inference, decode_lowstate, rotation
from .monitor import LiveView, LiveViewProcess
from .joystick import TOPIC, Receiver
from .sdk2_state import READER, Reader
from .shared_sensors import (
    CLOCK_LEAD_TOLERANCE,
    SharedSamples,
    SharedSensorsReader,
    SharedSticks,
    start_sensor_bridge,
)
from .velocity import VelocityEstimator, features
from .vision import read_depth, rectify_grid, stamp


class Samples:
    """Bounded buffers. LowState has no ROS header, so use local receipt time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.joints = deque(maxlen=256)
        self.images = deque(maxlen=8)
        self.odometry = deque(maxlen=16)
        self.calibration = None
        self.maps = None
        self.key = None

    def append(self, buffer, t, msg):
        with self.lock:
            buffer.append((t, msg))

    def calibrate(self, info):
        key = (info.width, info.height, info.header.frame_id, *info.p)
        with self.lock:
            if self.key != key:
                self.maps = rectify_grid(info)
                self.calibration = info
                self.key = key

    def aligned(self, now, stationary, pelvis_frame, estimator=None):
        with self.lock:
            if self.calibration is None or not self.images or not self.joints:
                raise NotReady("Waiting for depth, CameraInfo and LowState")
            info, maps = self.calibration, self.maps
            shot, image = self.images[-1]
            tick, current = self.joints[-1]
            pose_time, pose = min(self.joints, key=lambda pair: abs(pair[0] - shot))
            odom = self.odometry[-1] if self.odometry else None
        if not (
            -CLOCK_LEAD_TOLERANCE <= now - shot <= 0.080
            and -CLOCK_LEAD_TOLERANCE <= now - tick <= 0.020
            and abs(pose_time - shot) <= CLOCK_LEAD_TOLERANCE
        ):
            raise NotReady(
                f"Check clock sync and stream age (depth {(now - shot) * 1000:.0f}, "
                f"joints {(now - tick) * 1000:.0f}, pose {(pose_time - shot) * 1000:.0f} ms)"
            )
        depth = read_depth(image, info, maps)
        if estimator is not None:
            if stationary:
                raise ValueError("Use only one velocity source")
            acceleration = getattr(current.imu_state, "accelerometer", None)
            if acceleration is None:
                raise ValueError("Missing pelvis accelerometer. Rebuild the SDK2 reader for SJ2")
            if estimator.last == tick:
                raise NotReady("Repeated LowState sample")
            state = decode_lowstate(current, None)
            state.linear = estimator.step(features(state, acceleration), tick)
            return depth, state, decode_lowstate(pose, state.linear), now - shot
        if stationary:
            velocity = np.zeros(3)
        else:
            if odom is None or not -CLOCK_LEAD_TOLERANCE <= now - odom[0] <= 0.060:
                raise NotReady("Missing or stale pelvis odometry")
            if odom[1].child_frame_id != pelvis_frame:
                raise ValueError("Odometry twist must be expressed at the pelvis in pelvis axes")
            v = odom[1].twist.twist.linear
            velocity = np.array([v.x, v.y, v.z])
        state = decode_lowstate(current, velocity)
        if stationary and (np.max(abs(state.dq)) > 0.3 or np.linalg.norm(state.angular) > 0.15):
            raise NotReady("Motion detected during stationary calibration")
        return depth, state, decode_lowstate(pose, velocity), now - shot


def stream(args, node, samples, policy, view, executor, remote=None, sdk2=None, estimator=None, trace=None):
    start = time.monotonic()
    deadline = start
    last_good = None
    last_report = start - 2
    durations = deque(maxlen=100)
    ages = deque(maxlen=100)
    count = 0
    resets = 0
    label = "STATIC CHECK" if args.stationary else "ORIN / READ ONLY"
    if estimator is not None:
        label = "ESTIMATED VELOCITY / READ ONLY"
    if trace is not None:
        trace.write("ros_time_s,vx_m_s,vy_m_s,vz_m_s,resets\n")
    while (executor is None or executor.is_alive()) and (node is None or node.context.ok()):
        time.sleep(max(0.0, deadline - time.monotonic()))
        now = time.monotonic()
        if sdk2 is not None:
            sdk2.check()
        if hasattr(samples, "check"):
            samples.check()
        if args.seconds and now - start >= args.seconds:
            break
        deadline += DT
        if deadline < now:
            deadline = now + DT
        if last_good is not None and now - last_good > DT * 1.75:
            policy.reset()
            if estimator is not None:
                estimator.reset()
            resets += 1
            last_good = None
        try:
            sticks = None
            if remote is not None:
                try:
                    sticks = remote.read()
                except ValueError as exc:
                    raise NotReady(str(exc)) from exc
            if isinstance(samples, SharedSamples):
                ros_time = time.monotonic()
            elif node is not None:
                ros_time = node.get_clock().now().nanoseconds * 1e-9
            else:
                ros_time = time.time()
            depth, state, exposure, age = samples.aligned(
                ros_time, args.stationary, args.pelvis_frame, estimator
            )
        except NotReady as exc:
            if estimator is not None:
                estimator.reset()
            if last_good is not None:
                policy.reset()
                last_good = None
                resets += 1
            if now - last_report >= 2:
                print(exc, flush=True)
                last_report = now
            continue
        last_good = now
        if trace is not None:
            vx, vy, vz = state.linear
            trace.write(f"{estimator.last:.9f},{vx:.7f},{vy:.7f},{vz:.7f},{resets}\n")
        tick = time.monotonic()
        command = sticks.command() if sticks is not None else args.command
        out = policy.step(depth, state, command, exposure)
        elapsed = 1000 * (time.monotonic() - tick)
        count += 1
        durations.append(elapsed)
        ages.append(age * 1000)
        if view is not None and count % 5 == 1:
            if sticks is not None:
                out["sticks"] = sticks
            view.publish(dict(t=now - start, inference_ms=elapsed, age_ms=age * 1000, **out), label)
        if now - last_report >= 2:
            print(
                f"{count} samples, resets={resets}, "
                f"inference P95={np.percentile(durations, 95):.1f} ms, "
                f"depth age P95={np.percentile(ages, 95):.1f} ms"
                + (f", estimated COM m/s={np.round(state.linear, 3)}" if estimator is not None else ""),
                flush=True,
            )
            last_report = now
    elapsed_total = time.monotonic() - start
    if durations:
        print(
            f"finished: {count} samples in {elapsed_total:.1f} s "
            f"({count / elapsed_total:.1f} Hz), resets={resets}, "
            f"inference P95={np.percentile(durations, 95):.1f} ms, "
            f"depth age P95={np.percentile(ages, 95):.1f} ms",
            flush=True,
        )
    if executor is not None and not executor.is_alive() and node is not None and node.context.ok():
        raise RuntimeError("ROS subscriber thread stopped")
    if not durations:
        raise RuntimeError("No synchronized samples received")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--port", type=int, default=8765, help="Port for the optional --view dashboard")
    p.add_argument(
        "--view",
        action="store_true",
        help="Serve the read-only diagnostic dashboard (off by default to protect 50 Hz timing)",
    )
    p.add_argument("--seconds", type=float, default=0, help="0 runs until Ctrl+C")
    p.add_argument(
        "--stationary", action="store_true", help="Static inspection only, assume zero base speed"
    )
    p.add_argument(
        "--head", type=Path, help="JSON with xyz and wxyz for depth FLU relative to torso_link"
    )
    p.add_argument("--pelvis-frame", default="pelvis")
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--joystick",
        nargs="?",
        const=TOPIC,
        metavar="TOPIC",
        help="Read-only Unitree WirelessController for moving shadow observations",
    )
    source.add_argument(
        "--command",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Hypothetical policy command only",
    )
    p.add_argument("--depth", default="/camera/camera/depth/image_rect_raw")
    p.add_argument("--info", default="/camera/camera/depth/camera_info")
    joints = p.add_mutually_exclusive_group()
    joints.add_argument("--lowstate", default="/lowstate")
    joints.add_argument("--sdk2-interface", metavar="IFACE", help="Use the read-only SDK2 G1 receiver")
    velocities = p.add_mutually_exclusive_group()
    velocities.add_argument("--odom", default="/odom")
    velocities.add_argument("--velocity-model", type=Path, help="Experimental LowState-only COM estimator")
    p.add_argument("--velocity-csv", type=Path, help="New CSV for shadow estimates in pelvis axes")
    p.add_argument(
        "--no-bridge",
        action="store_true",
        help="Read ROS topics in this process instead of using the sensor bridge",
    )
    p.add_argument(
        "--view-in-process",
        action="store_true",
        help="With --view, render the dashboard in this process instead of a child process",
    )
    args = p.parse_args()
    if args.sdk2_interface is not None and (not args.sdk2_interface or not READER.is_file()):
        p.error("SDK2 requires an interface and a built outputs/sdk2/stepjepa_state")
    if args.stationary and args.velocity_model:
        p.error("--stationary forces zero speed and cannot test --velocity-model")
    if args.velocity_csv and not args.velocity_model:
        p.error("--velocity-csv requires --velocity-model")
    if args.stationary and (args.joystick is not None or any(args.command)):
        p.error("Static inspection requires zero command")
    if not args.stationary and not args.head:
        p.error("Supply a measured --head for moving observations")

    torch.set_num_threads(1)
    head = Head()
    if args.head:
        cfg = json.loads(args.head.read_text())
        head = Head(cfg["xyz"], cfg["wxyz"])
        rotation(head.wxyz)
        if np.shape(head.xyz) != (3,) or not np.isfinite(head.xyz).all():
            p.error("Invalid camera translation")
    else:
        print("Using nominal simulation extrinsics for static inspection only.")
    estimator = VelocityEstimator(args.velocity_model) if args.velocity_model else None
    if estimator is not None:
        print("Experimental simulation-trained COM estimate, no odometry, read-only.")
    bridge_mode = not args.no_bridge
    node = executor = remote = bridge = reader = view = samples = None
    rclpy_ready = False
    on_joint = None
    try:
        if bridge_mode:
            odom_topic = args.odom if (not args.stationary and estimator is None) else ""
            joystick_topic = args.joystick if args.joystick is not None else ""
            bridge = start_sensor_bridge(
                depth_topic=args.depth,
                info_topic=args.info,
                lowstate_topic=args.lowstate,
                sdk2_interface=args.sdk2_interface or "",
                sdk2_binary=READER if args.sdk2_interface else "",
                odom_topic=odom_topic,
                joystick_topic=joystick_topic,
            )
            reader = SharedSensorsReader(bridge.path)
            samples = SharedSamples(reader, bridge)
            remote = SharedSticks(reader) if args.joystick is not None else None
            if args.joystick is not None:
                print("Shadow input only. Other controllers may still act on the sticks.", flush=True)

        policy = Inference(args.device, 0, head)
        if torch.device(args.device).type == "cuda":
            print("Warming up CUDA inference...", flush=True)
            policy.warmup()
        if hasattr(samples, "check"):
            samples.check()

        if args.view:
            view = LiveView(args.port) if args.view_in_process else LiveViewProcess(args.port)
            view_port = args.port if args.view_in_process else view.port
            print(f"READ ONLY dashboard on 127.0.0.1:{view_port}", flush=True)
        else:
            print(
                "READ ONLY inference running (web dashboard disabled; pass --view to enable).",
                flush=True,
            )

        if not bridge_mode:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CameraInfo, Image

            samples = Samples()
            rclpy.init(args=[])
            rclpy_ready = True
            node = rclpy.create_node("stepjepa_shadow")

            def subscribe(typ, topic, callback):
                node.create_subscription(typ, topic, callback, qos_profile_sensor_data)

            subscribe(CameraInfo, args.info, samples.calibrate)
            subscribe(Image, args.depth, lambda msg: samples.append(samples.images, stamp(msg), msg))

            def on_joint(age, msg):
                samples.append(samples.joints, node.get_clock().now().nanoseconds * 1e-9 - age, msg)

            if not args.sdk2_interface:
                from unitree_hg.msg import LowState

                subscribe(LowState, args.lowstate, lambda msg: on_joint(0, msg))
            if not args.stationary and estimator is None:
                from nav_msgs.msg import Odometry

                subscribe(Odometry, args.odom, lambda msg: samples.append(samples.odometry, stamp(msg), msg))
            if args.joystick is not None:
                remote = Receiver()
                remote.subscribe(node, args.joystick)
                print("Shadow input only. Other controllers may still act on the sticks.", flush=True)
            executor = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
            executor.start()

        if not bridge_mode and args.sdk2_interface and node.get_parameter("use_sim_time").value:
            raise ValueError("SDK2 needs the system clock, disable ROS simulated time")
        sdk2_ctx = Reader(args.sdk2_interface, on_joint) if (not bridge_mode and args.sdk2_interface) else nullcontext()
        with sdk2_ctx as sdk2:
            with (args.velocity_csv.open("x") if args.velocity_csv else nullcontext()) as trace:
                stream(args, node, samples, policy, view, executor, remote, sdk2, estimator, trace)
    except KeyboardInterrupt:
        pass
    finally:
        if view is not None:
            view.close()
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
