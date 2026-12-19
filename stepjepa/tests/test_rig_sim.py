"""Hardware-free checks against the real SDK2 controller and the bundled DR policy."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from deploy.joystick import Sticks
from deploy.rig_sim import (
    BUNDLE,
    CASES,
    DEFAULT_DIR,
    DRIVER,
    Case,
    command,
    rollout,
    stick,
    verify_bundle,
)


class RigSimTests(unittest.TestCase):
    def test_manifest_and_reference(self):
        digest = verify_bundle()
        ref = BUNDLE.parents[1] / "sample" / "summary.json"
        self.assertEqual(json.loads(ref.read_text())["actor_sha256"], digest)

    def test_command_and_time(self):
        for name in ("walk18", "curve", "turn", "restart"):
            case = CASES[name]
            step = 0
            for duration, v, w in case.segments:
                self.assertEqual(command(case, step), (v, w))
                axes = Sticks(0, stick(v / 0.3), stick(-w))
                np.testing.assert_allclose(axes.command(), [v, 0, w], atol=1e-7)
                step += round(duration / 0.002)
                self.assertEqual(command(case, step - 1), (v, w))
            with self.assertRaises(IndexError):
                command(case, step)
        with self.assertRaises(ValueError):
            stick(1.01)

    @unittest.skipUnless(
        DRIVER.exists() and (DEFAULT_DIR / "g1.xml").is_file(),
        "Needs MuJoCo model and offline stepjepa_sim_drive",
    )
    def test_delayed_packets_and_plant(self):
        case = Case(
            "check",
            ((0.3, 0, 0), (0.3, 0.18, 0)),
            depth_ms=40,
            imu_ms=10,
            odom_ms=40,
            reply_ms=8,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run"
            result = rollout(case, path, "cpu")
            self.assertEqual(result["termination"], "duration")
            self.assertIsNone(result["zero_latch_s"])
            with np.load(path / "trace.npz", allow_pickle=False) as data:
                d, p = data["drive"], data["policy"]
                self.assertEqual((len(d), len(p)), (300, 30))
                self.assertEqual(data["points"].shape, (300, 2, 4, 3))
                self.assertTrue((data["load"][100:].mean(axis=0) > 50).all())
                np.testing.assert_array_equal(d["reply_seq"][4::10], p["seq"])
                np.testing.assert_array_equal(d["sent_ns"][4::10], p["answer_ns"])
                np.testing.assert_array_equal(d["requested"][4::10], p["clipped"])
                np.testing.assert_allclose(p["command"][15:, 0], 0.18, atol=1e-6)
                np.testing.assert_allclose(
                    p["linear"][2:], data["linear"][:-20:10], atol=1e-6
                )
                self.assertLessEqual(
                    np.max(abs(np.diff(d["before_effort"], axis=0))), 0.02401
                )
                self.assertTrue(np.isfinite(data["com"]).all())
                self.assertTrue(np.isfinite(p["action"]).all())
