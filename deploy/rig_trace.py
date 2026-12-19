"""Bounded supported-rig telemetry. Process samples only after the helper exits."""

from collections import deque
import os
import tempfile
import time

import numpy as np

from .control import to_sdk
from .g1 import SDK_NAMES


DRIVE = np.dtype([
    ("sent_ns", "<i8"), ("feedback_ns", "<i8"), ("reply_seq", "<u8"),
    ("phase", "<u4"), ("zero_latched", "<u4"),
] + [(field, "<f4", 29) for field in (
    "requested", "before_rate", "before_effort", "target", "kp", "kd",
    "dq_target", "tau_ff", "position", "velocity", "tau_est",
)] + [("feedback_tick", "<u4")])
POLICY = np.dtype([
    ("seq", "<u8"), ("answer_ns", "<i8"), ("phase", "<u4"),
    ("command", "<f4", 3), ("linear", "<f4", 3), ("gyro", "<f4", 3),
    ("action", "<f4", 29), ("raw", "<f4", 29), ("clipped", "<f4", 29),
])


def summarize(frames):
    for phase, label in ((2, "HOLD"), (3, "POLICY")):
        rows = frames[frames["phase"] == phase]
        if not len(rows):
            continue
        error = rows["target"] - rows["position"]
        effort = (rows["kp"] * error + rows["kd"] * (rows["dq_target"] - rows["velocity"])
                  + rows["tau_ff"])
        print(f"{label}: {len(rows)} writes, P95 absolute values (rad, Nm)", flush=True)
        for slot in (12, 13, 14):
            def percent(before, after):
                return 100 * np.mean(np.abs(rows[before][:, slot] - rows[after][:, slot]) > 1e-6)

            print(
                f"{SDK_NAMES[slot]} kp={rows['kp'][-1, slot]:.2f} kd={rows['kd'][-1, slot]:.3f} "
                f"error={np.percentile(abs(error[:, slot]), 95):.4f} "
                f"PD={np.percentile(abs(effort[:, slot]), 95):.2f} "
                f"tau_est={np.percentile(abs(rows['tau_est'][:, slot]), 95):.2f} "
                f"envelope={percent('requested', 'before_rate'):.1f}% "
                f"slew/range={percent('before_rate', 'before_effort'):.1f}% "
                f"effort={percent('before_effort', 'target'):.1f}%",
                flush=True,
            )


class RigTrace:
    def __init__(self, path):
        self.path = path
        self.replies = deque(maxlen=2000)

    def __enter__(self):
        self.buffer = tempfile.TemporaryFile(dir="/dev/shm")
        try:
            os.posix_fallocate(self.buffer.fileno(), 0, 15000 * DRIVE.itemsize)
            self.output = self.path.open("xb")
        except BaseException:
            self.buffer.close()
            raise
        return self

    def record(self, seq, phase, command, state, action, raw, clipped):
        self.replies.append((
            seq, time.monotonic_ns(), phase, command.copy(), state.linear.copy(),
            state.angular.copy(), to_sdk(action) if action is not None else np.nan,
            raw if raw is not None else np.nan, clipped if clipped is not None else np.nan,
        ))

    def __exit__(self, exc_type, exc, traceback):
        with self.buffer, self.output:
            frames = np.fromfile(self.buffer, dtype=DRIVE)
            frames = frames[frames["sent_ns"] > 0]
            frames = frames[np.argsort(frames["sent_ns"])]
            replies = np.array(list(self.replies), dtype=POLICY)
            np.savez(self.output, drive=frames, policy=replies, sdk_names=SDK_NAMES)
        print(f"Rig trace: {self.path}, {len(frames)} writes, {len(replies)} replies", flush=True)
        summarize(frames)
