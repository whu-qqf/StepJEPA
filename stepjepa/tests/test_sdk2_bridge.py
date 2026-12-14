"""No robot, ROS graph, or real robot topics. Optional SDK2 local DDS regression."""

import io
from pathlib import Path
import subprocess
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from deploy.g1 import Inference, WYS_FROM_SDK
from deploy.orin_shadow import decode_lowstate
from deploy.sdk2_state import Reader, decode_record

ROOT = Path(__file__).resolve().parents[2]
LOOP = ROOT / "outputs/sdk2/stepjepa_loopback"


def line(stamp):
    return f"SJ1 {stamp} 21 5 1 " + "0 " * 93 + "\n"


class TransportTests(unittest.TestCase):
    def test_record(self):
        ns, sample = decode_record(line(20))
        self.assertEqual((ns, sample.tick, sample.mode_machine), (20, 21, 5))
        self.assertEqual(len(sample.motor_state), 29)
        self.assertIsNone(sample.imu_state.accelerometer)
        sj2 = line(20).replace("SJ1", "SJ2").strip() + " 1 2 3"
        np.testing.assert_array_equal(decode_record(sj2)[1].imu_state.accelerometer, [1, 2, 3])
        with self.assertRaises(ValueError):
            decode_record(sj2[:-1] + "nan")
        for bad in (line(0)[:-6], line(-1), line(0).replace(" 1 ", " nan "), line(0).replace(" 1 ", " 0 ")):
            with self.assertRaises(ValueError):
                decode_record(bad)

    def test_reader_rejects_pipe_delay_and_eof(self):
        for age, n in ((0, 1), (300_000_000, 0)):
            received = []
            reader = Reader("lo", lambda t, sample: received.append(sample), binary=__file__)
            reader.process = SimpleNamespace(stdout=io.StringIO(line(1)))
            with patch("deploy.sdk2_state.time.monotonic_ns", return_value=1 + age):
                reader._read()
            with self.assertRaises(RuntimeError):
                reader.check()
            self.assertEqual(len(received), n)

    def test_stalled_receiver(self):
        reader = Reader("lo", None, binary=__file__)
        reader.last_ns = time.monotonic_ns() - 251_000_000
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            reader.check()

    @unittest.skipUnless(LOOP.is_file(), "Build the optional SDK2 test executable first")
    def test_sdk2_loopback_and_policy(self):
        torch.set_num_threads(1)
        with np.load(ROOT / "deploy/sample/rollout.npz", allow_pickle=False) as saved:
            data = dict(saved)
        sdk = np.argsort(WYS_FROM_SDK)
        q = data["q"][:, sdk]
        # Inactive command channel echoes measured angles. No motor gains or effort.
        rows = np.column_stack(
            (data["qpos"][:, 3:7], data["angular"], q, data["dq"][:, sdk], q, np.zeros_like(q))
        )
        proc = subprocess.run([LOOP], input=rows.astype("<f4").tobytes(), capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        records = [decode_record(s) for s in proc.stdout.decode().splitlines() if s.startswith("SJ2 ")]
        self.assertEqual(len(records), len(q))
        policy = Inference("cpu", 1)
        predictions = []
        for i, (stamp, msg) in enumerate(records):
            self.assertEqual(msg.tick, i + 1)
            np.testing.assert_allclose(msg.imu_state.accelerometer, [.1, -.2, 9.81])
            if i:
                self.assertGreater(stamp, records[i - 1][0])
            state = decode_lowstate(msg, data["linear"][i])
            np.testing.assert_array_equal(state.q, data["q"][i].astype(np.float32))
            np.testing.assert_array_equal(state.dq, data["dq"][i].astype(np.float32))
            result = policy.step(data["metres"][i], state, [0.6, 0, 0])
            predictions.append(result["action"])
        error = np.abs(np.stack(predictions) - data["action"])
        print(
            f"SDK2 DDS loopback: {len(records)} pairs, mean/max action error {error.mean():.8g}/{error.max():.8g}"
        )
        self.assertLessEqual(error.max(), 0.005)
