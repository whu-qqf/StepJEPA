"""Offline checks of the exact Python/native boundary and the single-policy responder."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np

from .adapter import BUNDLE, Runtime, artifacts
from .verify import RECORD, compare
from ..g1 import Inference, Q0, SDK_NAMES, NAMES, State, rotation
from ..rig import FIELDS, Responder, profile, template


def drive_check():
    # Send only a synthetic profile to the in-memory Drive unit test.
    data = template()
    data.update(unit_id="virtual", machine=5, tilt=.6, gyro=5, temp=60, settle=.1, duration=12)
    for joint in data["joints"].values():
        joint.update(zip(FIELDS, [-3, 3, 20, 1, 5, .3, 10, 60]))
    wire, _ = profile(data, "virtual", allow_policy=True)
    subprocess.run(["outputs/rig/stepjepa_drive_test"], input=wire + b"\n", check=True)
    print("E_MEMORY_DRIVE_TEST_OK")


def responder_check(runtime):
    model = Inference("cpu", runtime.delay, runtime=runtime)
    state = State(rotation([1, 0, 0, 0]), np.zeros(3), np.array([.025, 0, 0]), Q0, np.zeros(29))
    depth = np.full((36, 64), 1.5, dtype=np.float32)
    sample = (depth, state, state, 0)
    limits = np.tile([-.1, .1], (29, 1)).astype(np.float32)
    responder = Responder(model, limits, zero_only=True)
    model.warmup()
    with patch.object(runtime, "step", wraps=runtime.step) as spy:
        for seq in range(1, 4):
            drop = " DROP 2" if seq == 3 else ""
            answer = responder.answer(f"REQ {seq} 3 0 1 0{drop}", sample).split()
            actor, fpm = spy.call_args.args[1:3]
            np.testing.assert_array_equal(actor[67:96], np.zeros(29) if seq == 1 else accepted)
            np.testing.assert_array_equal(actor[96:], np.zeros(3))
            np.testing.assert_array_equal(actor[:3], state.linear.astype("f"))
            np.testing.assert_array_equal(actor[9:38], Q0)
            np.testing.assert_array_equal(fpm[9:], np.zeros(61))
            if seq == 1:
                accepted = model.previous.copy()
            if answer[:2] != [b"OK", str(seq).encode()] or len(answer) != 31:
                raise ValueError("Bad responder packet")
            target = Q0 + .25 * model.previous
            expected = np.clip(target[[NAMES.index(n) for n in SDK_NAMES]], *limits.T)
            np.testing.assert_array_equal(np.array(answer[2:], dtype="f"), expected)
    model.reset()
    np.testing.assert_allclose(model.step(depth, state, (0, 0, 0))["action"], accepted,
                               atol=1e-5, rtol=1e-5)
    model.reset()
    walking = Responder(model, limits)
    with patch.object(runtime, "step", wraps=runtime.step) as spy:
        for seq, axis in enumerate((0, 1, 0), start=1):
            walking.answer(f"REQ {seq} 3 0 {axis} 0", sample)
            actor, fpm = spy.call_args.args[1:3]
            expected = np.array([.30 * axis, 0, 0], dtype="f")
            np.testing.assert_array_equal(actor[96:], expected)
            np.testing.assert_array_equal(fpm[9:12], expected)
    for bad in [np.zeros(766), np.full(767, np.nan)]:
        with np.testing.assert_raises(ValueError):
            runtime.step_raw(bad)


def run_checks(run):
    identity = artifacts(run)
    frames = np.fromfile(BUNDLE / "fixtures/frames.f32", dtype="<f4").reshape(400, 767)
    rows = np.empty((2, 400), dtype=RECORD)
    for delay in (0, 1):
        rt = Runtime(run, delay)
        try:
            rt.warmup(40)
            for i, (row, x) in enumerate(zip(rows[delay], frames)):
                depth, actor, fpm, K, q, t, a = np.split(x, [576, 675, 745, 754, 758, 761])
                start = time.perf_counter_ns()
                y = rt.step(depth.reshape(18, 32), actor, fpm, K.reshape(3, 3), q, t, a.reshape(2, 3))
                row["ms"] = (time.perf_counter_ns() - start) * 1e-6
                expected_depth = frames[max(0, i - delay), :576]
                np.testing.assert_array_equal(y["depth"].ravel(), expected_depth)
                row["values"] = np.concatenate([y[k].ravel() for k in (
                    "coarse", "feet_body", "height", "support_probability", "actor_observation", "action"
                )])
            responder_check(rt)
        finally:
            rt.close()
    rows.tofile(run / "adapter.bin")
    cases = compare(BUNDLE, run / "adapter.bin")
    (run / "adapter.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
    if not all(c["pass"] for c in cases.values()) or identity != artifacts(run):
        raise RuntimeError("Adapter validation failed")
    with (run / "receipt.json").open("x") as f:
        json.dump(identity, f, indent=2)
    print("E_ADAPTER_OK", identity["backend"], run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--drive-test", action="store_true")
    args = parser.parse_args()
    if args.drive_test:
        drive_check()
    elif args.run:
        run_checks(args.run.resolve(strict=True))
    else:
        parser.error("Supply a run path or --drive-test")
