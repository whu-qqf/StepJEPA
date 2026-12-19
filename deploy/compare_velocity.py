"""Read-only G1 velocity comparison. No motion client, commands or camera."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .g1 import DT, decode_lowstate
from .sdk2_state import Reader
from .velocity import VelocityEstimator, features


def capture(interface, topic, frame, seconds):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    samples, odometry = [], []
    next_sample = None

    def on_state(age, msg):
        nonlocal next_sample
        stamp = time.monotonic() - age
        if msg.mode_machine != 5 or msg.mode_pr != 0:
            raise ValueError("Expected G1 machine 5 in PR mode")
        if next_sample is None:
            next_sample = stamp
        if stamp >= next_sample:
            samples.append((stamp, msg))
            next_sample += DT

    def on_odom(msg):
        received = time.monotonic()
        if msg.child_frame_id != frame:
            raise ValueError(f"Expected {frame}, received {msg.child_frame_id}")
        velocity = msg.twist.twist.linear
        header = msg.header.stamp
        odometry.append((received, header.sec + 1e-9 * header.nanosec,
                         velocity.x, velocity.y, velocity.z))

    rclpy.init()
    node = rclpy.create_node("stepjepa_velocity_comparison")
    try:
        node.create_subscription(Odometry, topic, on_odom, qos_profile_sensor_data)
        with Reader(interface, on_state) as reader:
            deadline = time.monotonic() + 10
            while not samples or not odometry:
                reader.check()
                if time.monotonic() > deadline:
                    raise RuntimeError("Waiting for SDK2 LowState and odometry timed out")
                rclpy.spin_once(node, timeout_sec=0.05)
            start = time.monotonic()
            print(f"READ ONLY: recording {seconds:g} s", flush=True)
            while time.monotonic() < start + seconds:
                reader.check()
                rclpy.spin_once(node, timeout_sec=DT)
            reader.check()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return [(stamp, msg) for stamp, msg in samples if start <= stamp < start + seconds], odometry


def compare(samples, odometry, estimator):
    stamps = np.array([stamp for stamp, msg in samples])
    if len(stamps) < 100 or np.any((np.diff(stamps) < .010) | (np.diff(stamps) > .035)):
        raise ValueError("Need at least 100 consecutive LowState samples at 10–35 ms intervals")
    odometry = np.asarray(odometry, dtype=float)
    if not len(odometry) or not np.isfinite(odometry).all() or np.any(np.diff(odometry[:, 0]) <= 0):
        raise ValueError("Missing, nonfinite or unordered odometry")
    indices = np.searchsorted(odometry[:, 0], stamps, side="right") - 1
    if np.any(indices < 0) or np.any(stamps - odometry[indices, 0] > .060):
        raise ValueError("Missing or stale odometry at LowState receipt")
    inputs = np.stack([
        features(decode_lowstate(msg, None), msg.imu_state.accelerometer)
        for stamp, msg in samples
    ])
    estimator.reset()
    estimates = np.stack([estimator.step(row, stamp) for row, stamp in zip(inputs, stamps)])
    return dict(
        state_s=stamps, tick=np.array([msg.tick for stamp, msg in samples]),
        features=inputs, gru_com=estimates, odom=odometry[indices, 2:],
        odom_s=odometry[indices, 0], odom_header_s=odometry[indices, 1],
    )


def report(data):
    stamps = data["state_s"]
    warm = stamps >= stamps[0] + 1
    inputs = data["features"][warm]
    residual = np.linalg.norm(inputs[:, 6:9] + 9.81 * inputs[:, 3:6], axis=1)
    print(f"{len(stamps)} pairs, {(len(stamps)-1)/np.ptp(stamps):.2f} Hz, "
          f"odom age P95 {1e3*np.percentile(stamps-data['odom_s'], 95):.2f} ms")
    print(f"After 1 s warmup: max |dq| {abs(inputs[:, 38:]).max():.4f} rad/s, "
          f"max |gyro| {np.linalg.norm(inputs[:, :3], axis=1).max():.4f} rad/s, "
          f"median static specific-force residual {np.median(residual):.4f} m/s²")
    for field in ("odom", "gru_com"):
        velocity = data[field][warm]
        speed = np.linalg.norm(velocity, axis=1)
        print(f"{field}: median xyz {np.median(velocity, axis=0).round(5)}, "
              f"speed P95 {np.percentile(speed, 95):.5f} m/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--odom", default="/dog_odom")
    parser.add_argument("--pelvis-frame", default="robot_center")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 3 <= args.seconds <= 120 or args.output.exists():
        parser.error("Use 3–120 seconds and a new output path")
    torch.set_num_threads(1)
    estimator = VelocityEstimator(Path(__file__).with_name("velocity.pt"))
    samples, odometry = capture(args.interface, args.odom, args.pelvis_frame, args.seconds)
    data = compare(samples, odometry, estimator)
    with args.output.open("xb") as output:
        np.savez(output, **data, topic=args.odom, child_frame=args.pelvis_frame)
    report(data)


if __name__ == "__main__":
    main()
