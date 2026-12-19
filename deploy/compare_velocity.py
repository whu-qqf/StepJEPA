"""Read-only G1 velocity comparison. No motion client, commands or camera."""

import argparse
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .g1 import DT, decode_lowstate
from .sdk2_state import READER, Reader
from .velocity import WIDTH, VelocityEstimator, features


# Dense numerical rows. The native callback never retains Python LowState messages.
SAMPLE = np.dtype([("state_s", "<f8"), ("tick", "<i8"), ("features", "<f4", WIDTH)])
WAIT_S = 10


class CaptureBuffer:
    """One writer per stream. Read the arrays only after the reader has joined."""

    def __init__(self, seconds):
        if not 0 < seconds <= 120:
            raise ValueError("Expected a positive capture of at most 120 seconds")
        # Include startup time and the last spin. Overflow fails instead of dropping samples.
        capacity_s = seconds + WAIT_S + 2
        self.samples = np.empty(int(capacity_s / DT) + 1, dtype=SAMPLE)
        self.odom = np.empty((int(capacity_s * 500), 9))
        self.states = self.packets = 0
        self.next_sample = None

    def state(self, stamp, msg):
        if msg.mode_machine != 5 or msg.mode_pr != 0:
            raise ValueError("Expected G1 machine 5 in PR mode")
        if self.next_sample is None:
            self.next_sample = stamp
        if stamp < self.next_sample:
            return
        if self.states == len(self.samples):
            raise BufferError("LowState capture buffer full")
        x = features(decode_lowstate(msg, None), msg.imu_state.accelerometer)
        self.samples[self.states] = stamp, msg.tick, x
        self.states += 1
        self.next_sample += DT

    def odometry(self, received, ros_now, msg, frame):
        if msg.child_frame_id != frame:
            raise ValueError(f"Expected {frame}, received {msg.child_frame_id}")
        if self.packets == len(self.odom):
            raise BufferError("Odometry capture buffer full")
        omega = msg.twist.twist.angular
        velocity = msg.twist.twist.linear
        header = msg.header.stamp
        self.odom[self.packets] = (
            received,
            header.sec + 1e-9 * header.nanosec,
            velocity.x,
            velocity.y,
            velocity.z,
            ros_now,
            omega.x,
            omega.y,
            omega.z,
        )
        self.packets += 1

    def finish(self, start, end):
        states = self.samples[: self.states]
        lo, hi = np.searchsorted(states["state_s"], [start, end])
        # Retain the preceding packet for causal pairing at the left boundary.
        return states[lo:hi], self.odom[: self.packets]


def capture(interface, topic, frame, seconds, reader_binary=READER, *, timing=None):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    buf = CaptureBuffer(seconds)
    if timing is not None:
        # Native timestamp, reader callback entry, tick. Store only numeric values.
        native = np.empty((int((seconds + WAIT_S + 2) * 2000), 3))
        pauses = np.empty((4096, 3))
        count = 0
        gc_start = None

    def mark(phase, info):
        nonlocal count, gc_start
        now = time.monotonic()
        if phase == "start":
            gc_start = now
        elif gc_start is not None:
            if count < len(pauses):
                pauses[count] = info["generation"], gc_start, now
            count += 1
            gc_start = None

    def on_state(age, msg):
        stamp = reader.last_ns * 1e-9
        if timing is not None:
            if reader.received > len(native):
                raise BufferError("LowState timing buffer full")
            native[reader.received - 1] = stamp, time.monotonic(), msg.tick
        buf.state(stamp, msg)

    def on_odom(msg):
        buf.odometry(
            time.monotonic(), node.get_clock().now().nanoseconds * 1e-9, msg, frame
        )

    rclpy.init()
    node = rclpy.create_node("stepjepa_velocity_comparison")
    try:
        node.create_subscription(Odometry, topic, on_odom, qos_profile_sensor_data)
        reader = Reader(interface, on_state, binary=reader_binary)
        with reader:
            deadline = time.monotonic() + WAIT_S
            while not buf.states or not buf.packets:
                reader.check()
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        "Waiting for SDK2 LowState and odometry timed out"
                    )
                rclpy.spin_once(node, timeout_sec=0.05)
            print(f"READ ONLY: recording {seconds:g} s", flush=True)
            if timing is not None:
                timing["gc_enabled"] = gc.isenabled()
                gc.callbacks.append(mark)
            try:
                start = time.monotonic()
                end = start + seconds
                while time.monotonic() < end:
                    reader.check()
                    rclpy.spin_once(node, timeout_sec=DT)
                reader.check()
            finally:
                if timing is not None:
                    gc.callbacks.remove(mark)
        reader.check()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if timing is not None:
        lo, hi = np.searchsorted(native[: reader.received, 0], [start, end])
        timing.update(
            capture_window_s=np.array([start, end]),
            native_timing=native[lo:hi],
            gc_events=pauses[:count],
            gc_events_dropped=max(0, count - len(pauses)),
        )
    return buf.finish(start, end)


def sensor_rows(samples, odometry):
    if not len(samples):
        raise ValueError("No LowState samples")
    if isinstance(samples, np.ndarray) and samples.dtype == SAMPLE:
        return dict(
            state_s=samples["state_s"],
            tick=samples["tick"],
            features=samples["features"],
            odom_packets=odometry,
        )
    # Offline callers can still supply legacy (time, LowState) pairs.
    return dict(
        state_s=np.array([stamp for stamp, _ in samples]),
        tick=np.array([msg.tick for _, msg in samples]),
        features=np.stack(
            [
                features(decode_lowstate(msg, None), msg.imu_state.accelerometer)
                for _, msg in samples
            ]
        ),
        odom_packets=np.asarray(odometry, dtype=float),
    )


def pair(rows, estimator, offset=None):
    stamps = rows["state_s"]
    if (
        len(stamps) < 100
        or not np.isfinite(stamps).all()
        or np.any((np.diff(stamps) < 0.010) | (np.diff(stamps) > 0.035))
    ):
        raise ValueError(
            "Need at least 100 consecutive LowState samples at 10–35 ms intervals"
        )
    odometry = rows["odom_packets"]
    if (
        not len(odometry)
        or odometry.ndim != 2
        or odometry.shape[1] not in (5, 9)
        or not np.isfinite(odometry[:, :5]).all()
        or np.any(np.diff(odometry[:, 0]) <= 0)
    ):
        raise ValueError("Missing, nonfinite or unordered odometry")
    indices = np.searchsorted(odometry[:, 0], stamps, side="right") - 1
    if np.any(indices < 0) or np.any(stamps - odometry[indices, 0] > 0.060):
        raise ValueError("Missing or stale odometry at LowState receipt")
    packet = odometry[indices]
    estimator.reset()
    estimates = np.stack(
        [estimator.step(x, t) for x, t in zip(rows["features"], stamps)]
    )
    data = dict(
        **rows,
        gru_com=estimates,
        odom=packet[:, 2:5],
        odom_s=packet[:, 0],
        odom_header_s=packet[:, 1],
    )
    if packet.shape[1] == 9:
        data.update(odom_ros_s=packet[:, 5], odom_omega=packet[:, 6:9])
    if offset is not None:
        offset = np.asarray(offset, dtype=float)
        if (
            offset.shape != (3,)
            or not np.isfinite(offset).all()
            or "odom_omega" not in data
        ):
            raise ValueError(
                "Need finite XYZ offset and angular measurements from the same packet"
            )
        delta = np.zeros_like(data["odom"])
        if np.any(offset):
            if not np.isfinite(data["odom_omega"]).all():
                raise ValueError("Invalid odometry angular velocity")
            delta = np.cross(data["odom_omega"], offset)
        data.update(offset_to_com_m=offset, odom_com=data["odom"] + delta)
    return data


def compare(samples, odometry, estimator):
    return pair(sensor_rows(samples, odometry), estimator)


def report(data):
    stamps = data["state_s"]
    warm = stamps >= stamps[0] + 1
    inputs = data["features"][warm]
    residual = np.linalg.norm(inputs[:, 6:9] + 9.81 * inputs[:, 3:6], axis=1)
    print(
        f"{len(stamps)} pairs, {(len(stamps) - 1) / np.ptp(stamps):.2f} Hz, "
        f"time since last odom callback P95 {1e3 * np.percentile(stamps - data['odom_s'], 95):.2f} ms"
    )
    print(
        f"After 1 s warmup: max |dq| {abs(inputs[:, 38:]).max():.4f} rad/s, "
        f"max |gyro| {np.linalg.norm(inputs[:, :3], axis=1).max():.4f} rad/s, "
        f"median static specific-force residual {np.median(residual):.4f} m/s²"
    )
    if "odom_ros_s" in data:
        packets = data["odom_packets"]
        age = packets[:, 5] - packets[:, 1]
        if np.all(packets[:, 1] > 0) and np.isfinite(age).all():
            print(
                "ROS callback minus header P50/P95 (ms, requires synchronized clocks)",
                np.round(np.percentile(age * 1e3, [50, 95]), 2),
            )
        else:
            print("Missing ROS timestamps")
        print(
            "Repeated / reversed ROS headers",
            np.sum(np.diff(packets[:, 1]) == 0),
            np.sum(np.diff(packets[:, 1]) < 0),
        )
    for field in ("odom", "gru_com", "odom_com"):
        if field not in data:
            continue
        velocity = data[field][warm]
        speed = np.linalg.norm(velocity, axis=1)
        print(
            f"{field}: median xyz {np.median(velocity, axis=0).round(5)}, "
            f"speed P95 {np.percentile(speed, 95):.5f} m/s"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--odom", default="/dog_odom")
    parser.add_argument("--pelvis-frame", default="robot_center")
    parser.add_argument(
        "--reader-dir",
        type=Path,
        choices=[Path("outputs/sdk2"), Path("outputs/rig")],
        default=READER.parent,
    )
    parser.add_argument(
        "--offset-to-com-m",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Verified odometry reference to pelvis COM, in pelvis axes (m). No correction by default.",
    )
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 3 <= args.seconds <= 120 or args.output.exists():
        parser.error("Use 3–120 seconds and a new output path")
    torch.set_num_threads(1)
    model = Path(__file__).with_name("velocity.pt")
    estimator = VelocityEstimator(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    timing = {}
    samples, odometry = capture(
        args.interface,
        args.odom,
        args.pelvis_frame,
        args.seconds,
        args.reader_dir / READER.name,
        timing=timing,
    )
    rows = sensor_rows(samples, odometry)
    metadata = dict(
        **timing,
        topic=args.odom,
        child_frame=args.pelvis_frame,
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
    )
    try:
        data = pair(rows, estimator, args.offset_to_com_m)
    except ValueError as error:
        with args.output.open("xb") as output:
            np.savez(output, **rows, **metadata, pairing_error=str(error))
        print(f"Unpaired sensor rows saved to {args.output}")
        raise
    with args.output.open("xb") as output:
        np.savez(output, **data, **metadata)
    report(data)


if __name__ == "__main__":
    main()
