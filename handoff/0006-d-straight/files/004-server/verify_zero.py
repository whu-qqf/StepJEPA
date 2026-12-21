"""Exercise only in-memory replies, synthetic feedback and the native unit-test binary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
ACTOR = "385282596ec75deff9f68b937366c6e54078c89361a60b4766b62de70ccabf51"
PROFILE = "9e0ed1ccc8ee3566be4ad9dcbf027ffc1c5dcdea25975abac1cc02003a63bf88"


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def verify():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=["cpu", "cuda:0"])
    device = parser.parse_args().device
    os.chdir(ROOT)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], check=True)
    need(not os.getenv("STEPJEPA_TEST_DRIVER"), "Unexpected external test driver")
    sys.path[:0] = [str(ROOT), str(ROOT / "stepjepa/tests")]
    import numpy as np
    import torch
    from deploy import g1, rig, shared_sensors as ss
    import test_rig
    torch.set_num_threads(1)
    need(g1.BUNDLE.resolve() == ROOT / "deploy/stepjepa/weights", "Wrong bundle")
    need(test_rig.DRIVER.resolve() == ROOT / "outputs/rig/stepjepa_drive_test", "Test path")
    need(hashlib.sha256((g1.BUNDLE/"actor.ts").read_bytes()).hexdigest() == ACTOR, "Actor")
    meta = json.loads((g1.BUNDLE/"manifest.json").read_bytes())
    need(meta["candidate"] == "D" and meta["weights"]["actor.ts"]["sha256"] == ACTOR, "Expected D")
    need(meta["checkpoint_sha256"] == "a5acdf7d233aa39dc2fc4076d3dd5fb0f19e176ca17bd9bbd33910ddd06de229", "Checkpoint")
    for name, item in meta["weights"].items():
        need(hashlib.sha256((g1.BUNDLE/name).read_bytes()).hexdigest() == item["sha256"], name)
    data = Path("trial.json").read_bytes()
    need(hashlib.sha256(data).hexdigest() == PROFILE, "Trial profile")
    cfg = json.loads(data, object_pairs_hook=rig.unique_fields)
    _, limits = rig.profile(cfg, cfg["unit_id"], allow_policy=True)
    tests = ["fresh_observation_retry", "velocity_selection", "profile", "supervisor_protocol",
             "zero_only", "waist_trace", "native_interlocks"]
    suite = unittest.TestSuite(test_rig.RigTests("test_" + n) for n in tests)
    status = unittest.TextTestRunner(verbosity=2).run(suite)
    need(status.wasSuccessful() and not status.skipped and status.testsRun == 7, "Unit tests")
    policy = g1.Inference(device, 0, fast=True)
    policy.warmup()
    rt = policy.runtime
    need(device == "cpu" or rt._graph is not None, "CUDA graph unavailable")
    ref = json.loads(Path("reference.json").read_bytes())
    with torch.inference_mode():
        y = torch.cat([rt.actor(row[None]) for row in torch.tensor(ref["x"], dtype=torch.float32)])
        expected = torch.tensor(ref["y"], dtype=torch.float32)
        torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-4)
        err = float((y-expected).abs().max())
        bev_err = None
        if device != "cpu":
            cpu = torch.jit.load(str(g1.BUNDLE/"bev_sru.ts"), map_location="cpu").eval()
            rng = torch.Generator().manual_seed(417)
            bev_err = [0.,0.]
            for i in range(16):
                inputs = [torch.randn(*shape, generator=rng) for shape in [(1,8,2,21,23),(1,8,99)]]
                ref_out = cpu(*inputs)
                out = rt.reconstructor(*(x.to(device) for x in inputs))
                for k,(a,b) in enumerate(zip(ref_out,out,strict=True)):
                    need(torch.isfinite(a).all() and torch.isfinite(b).all(), "BEV nonfinite")
                    bev_err[k] = max(bev_err[k], (a-b.cpu()).abs().max().item())
            print("D_BEV_CPU_CUDA_MAXABS", bev_err, flush=True)

    path = ss.create_shared_file()
    try:
        with tempfile.TemporaryDirectory() as tmp, ss.SharedSensorsWriter(path) as w, \
                ss.SharedSensorsReader(path) as r:
            samples = ss.SharedSamples(r, expected_machine=5)
            tracefile = Path(tmp) / "test.npz"
            with rig.RigTrace(tracefile) as trace:
                responder = rig.Responder(policy, limits, trace=trace, zero_only=True)
                for k in range(103):
                    t = 100. + k * .02
                    v = np.array([.12*np.sin(k/9), -.04, .002], dtype=np.float32)
                    w.write_camera(t, "test", depth=np.ones((36, 64), np.float32))
                    w.write_robot(mode_pr=0, n_motor=29, tick=k+1, mode_machine=5,
                                  q=rig.to_sdk(g1.Q0), dq=np.zeros(29), quat=[1,0,0,0],
                                  gyro=np.zeros(3), accel=[0,0,9.81], has_accel=True, recv=t)
                    w.write_torso_imu(recv=t, quat=[1,0,0,0], gyro=np.zeros(3))
                    w.write_odom(recv=t, host_mono=t, child_frame="robot_center", linear=v)
                    sample = samples.aligned(t, False, "robot_center")
                    prev = policy.previous.copy()
                    phase = min(k, 3)
                    axes = "0 0 0" if k < 3 else ("-1 1 1" if k%2 else "1 .8 -1")
                    answer = responder.answer(f"REQ {k+1} {phase} {axes}", sample).split()
                    need(answer[:2] == [b"OK", str(k+1).encode()], "Sequence")
                    if phase < 3:
                        need(len(answer) == 2, "Unexpected targets")
                        continue
                    obs = rt._state[-1]
                    need(not obs[96:99].any(), "Nonzero velocity command")
                    np.testing.assert_array_equal(obs[:3], v)
                    np.testing.assert_array_equal(rt._previous_fpm_state[:3], v)
                    np.testing.assert_array_equal(obs[67:96], prev)
                    raw = rig.to_sdk(g1.Q0 + .25 * policy.previous)
                    target = np.clip(raw, *limits.T)
                    need(np.isfinite(raw).all(), "Nonfinite target")
                    np.testing.assert_array_equal(np.asarray(answer[2:], np.float32), target)
            with np.load(tracefile, allow_pickle=False) as f:
                rows = f["policy"]
                need(len(f["drive"]) == 0 and len(rows) == 103, "Unexpected trace length")
                need(not rows["command"].any() and np.all(rows["linear"][:,1] != 0),
                     "Expected zero command and nonzero feedback")
    finally:
        Path(path).unlink(missing_ok=True)
    print("D_ZERO_OFFLINE_OK", json.dumps(dict(device=device, actor=ACTOR, test_count=7,
          reference_error=err, cuda_graph=rt._graph is not None, bev_maxabs=bev_err, synthetic_policy_frames=100, drive_writes=0)))


if __name__ == "__main__":
    verify()
