"""Read-only SDK2 LowState transport. Runs the receiver in a separate process."""

import argparse
from collections import deque
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np

READER = Path("outputs/sdk2/stepjepa_state")


def decode_record(line):
    """SDK2 helper emits CLOCK_MONOTONIC receipt time and CRC-checked PR state."""
    fields = line.split()
    if not fields or len(fields) != {"SJ1": 98, "SJ2": 101}.get(fields[0]):
        raise ValueError("Unexpected SDK2 state record")
    stamp, tick, machine = map(int, fields[1:4])
    if stamp < 0 or not 0 <= tick < 2**32 or not 0 <= machine < 256:
        raise ValueError("Invalid SDK2 state header")
    values = np.asarray(fields[4:], dtype=np.float32)
    if not np.isfinite(values).all() or abs(np.linalg.norm(values[:4]) - 1) >= 0.02:
        raise ValueError("Invalid SDK2 state values")
    joints = values[7:94].reshape(29, 3)
    msg = SimpleNamespace(
        tick=tick,
        mode_machine=machine,
        mode_pr=0,
        imu_state=SimpleNamespace(
            quaternion=values[:4],
            gyroscope=values[4:7],
            accelerometer=values[94:] if fields[0] == "SJ2" else None,
        ),
        motor_state=[SimpleNamespace(q=q, dq=dq, tau_est=tau) for q, dq, tau in joints],
    )
    return stamp, msg


class Reader:
    """Propagate reader errors. Never timestamp delayed pipe contents as fresh."""

    def __init__(self, interface, handler, binary=READER):
        self.command = [str(Path(binary).resolve(strict=True)), interface]
        self.handler = handler
        self.failure = None
        self.closing = threading.Event()
        self.last_ns = None
        self.received = 0
        self.thread = threading.Thread(target=self._read, name="sdk2-state", daemon=True)

    def _read(self):
        try:
            for line in self.process.stdout:
                if self.closing.is_set():
                    return
                if not line.startswith(("SJ1 ", "SJ2 ")):
                    continue  # SDK initialization messages
                stamp, msg = decode_record(line)
                age_ns = time.monotonic_ns() - stamp
                if age_ns < 0 or age_ns >= 250_000_000:
                    raise ValueError("SDK2 pipe delay or clock mismatch")
                if self.last_ns is not None and not 0 < stamp - self.last_ns < 250_000_000:
                    raise ValueError("SDK2 timestamp discontinuity")
                msg.sdk_ns = stamp
                self.last_ns = stamp
                self.received += 1
                self.handler(age_ns * 1e-9, msg)
            if not self.closing.is_set():
                raise RuntimeError("SDK2 receiver stopped. Check its stderr and network interface")
        except Exception as exc:
            self.failure = exc

    def check(self):
        if self.failure is not None:
            raise RuntimeError(f"SDK2 state stream failed: {self.failure}") from self.failure
        if self.last_ns is not None and time.monotonic_ns() - self.last_ns >= 250_000_000:
            raise RuntimeError("SDK2 LowState stalled")
        if self.last_ns is None and time.monotonic() - self.start > 12:
            raise RuntimeError("SDK2 did not start receiving LowState")

    def __enter__(self):
        self.start = time.monotonic()
        self.process = subprocess.Popen(
            self.command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True
        )
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.closing.set()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join(timeout=2)
        self.process.stdout.close()


def check_rest(samples, path):
    """Offline inference on stationary LowState samples, independent of ROS and the camera."""
    import torch
    from .g1 import decode_lowstate
    from .velocity import VelocityEstimator, features

    torch.set_num_threads(1)
    estimator = VelocityEstimator(path)
    speeds, residuals = [], []
    if len(samples) < 100:
        raise ValueError("Need at least two seconds of stationary measurements")
    for stamp, msg in samples:
        state = decode_lowstate(msg, None)
        if np.max(abs(state.dq)) > 0.3 or np.linalg.norm(state.angular) > 0.15:
            raise ValueError("Motion during rest check")
        if estimator.last is not None and not 0.010 <= stamp - estimator.last <= 0.035:
            raise ValueError("Irregular LowState cadence, repeat the rest check")
        x = features(state, getattr(msg.imu_state, "accelerometer", None))
        residuals.append(np.linalg.norm(x[6:9] + 9.81 * x[3:6]))
        speeds.append(estimator.step(x, stamp))
    residual = np.median(residuals)
    if residual > 1.0:
        raise ValueError(
            f"Check accelerometer axes, units and gravity convention (residual {residual:.2f} m/s^2)"
        )
    v = np.array(speeds[50:])
    return np.median(v, axis=0), np.percentile(np.linalg.norm(v, axis=1), 95), residual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interface", required=True)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument(
        "--rest-model", type=Path, help="Check a simulation-trained estimator on stationary measurements"
    )
    args = p.parse_args()
    if not READER.is_file():
        p.error("Build outputs/sdk2/stepjepa_state first (G1_ORIN_zh.md section 6.4)")
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        p.error("Expected a positive duration")
    recent = deque(maxlen=2000)

    samples = deque(maxlen=1000)
    next_sample = None

    def record(age, msg):
        nonlocal next_sample
        if args.rest_model:
            stamp = time.monotonic() - age
            if next_sample is None or stamp >= next_sample:
                samples.append((stamp, msg))
                next_sample = (stamp if next_sample is None else next_sample) + 0.020
        recent.append((age * 1000, msg.tick, msg.mode_machine))

    with Reader(args.interface, record) as reader:
        while time.monotonic() - reader.start < args.seconds:
            reader.check()
            time.sleep(0.1)
        reader.check()
        if not recent:
            raise RuntimeError("No valid SDK2 samples")
        snapshot = recent.copy()
        p95 = np.percentile([s[0] for s in snapshot], 95)
        print(
            f"READ ONLY  frames={reader.received}  tick={snapshot[-1][1]}  "
            f"machine={snapshot[-1][2]}  pipe_delay_p95_ms={p95:.3f}"
        )

    if args.rest_model:
        median, p95, residual = check_rest(samples, args.rest_model)
        print(
            f"READ ONLY  velocity_median_m_s={median}  speed_p95_m_s={p95:.4f}  "
            f"static_accel_residual_m_s2={residual:.4f}"
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
