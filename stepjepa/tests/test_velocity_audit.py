"""Read-only pairing and protection analysis, no ROS or SDK required."""

import unittest
from pathlib import Path
import numpy as np
import torch
from deploy.compare_velocity import pair
from deploy.g1 import SDK_NAMES
from deploy.rig_trace import DRIVE, POLICY
from deploy.velocity import VelocityEstimator
from deploy.velocity_audit import trace_summary, velocity_summary


class VelocityAuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.estimator = VelocityEstimator(
            Path(__file__).resolve().parents[2] / "deploy/velocity.pt"
        )
        n = 110
        t = 10 + np.arange(n) * 0.02
        packets = np.zeros((n, 9))
        packets[:, 0] = t - 0.012
        packets[:, 1] = 1000 + t - 0.040
        packets[:, 2] = np.arange(n)
        packets[:, 5] = 1000 + t - 0.012
        packets[:, 7] = 2
        x = np.zeros((n, 67), np.float32)
        x[:, 5] = -1
        x[:, 8] = 9.81
        self.rows = dict(state_s=t, features=x, tick=np.arange(n), odom_packets=packets)
        self.drive = np.zeros(n, DRIVE)
        self.drive["sent_ns"] = np.rint(t * 1e9)
        self.drive["feedback_ns"] = self.drive["sent_ns"] - 1000000
        self.drive["feedback_tick"] = np.arange(n)
        self.trace = dict(drive=self.drive, sdk_names=SDK_NAMES)
        self.profile = dict(joints={name: dict(speed=5) for name in SDK_NAMES})

    def test_com_and_clocks(self):
        data = pair(self.rows, self.estimator, [0, 0, -0.1])
        np.testing.assert_allclose(data["odom_com"][:, 0], np.arange(110) - 0.2)
        r = velocity_summary(data)
        self.assertAlmostEqual(r["callback_to_state_ms"]["p95"], 12)
        self.assertAlmostEqual(r["callback_minus_header_ms_if_synchronized"]["p50"], 28)
        self.assertAlmostEqual(r["header_to_state_ms_if_synchronized"]["p50"], 40)
        self.assertNotIn("odom_com", pair(self.rows, self.estimator))
        self.rows["odom_packets"][0, 1] = 0
        r = velocity_summary(pair(self.rows, self.estimator))
        self.assertNotIn("header_to_state_ms_if_synchronized", r)
        self.assertEqual(r["invalid_headers"], 1)

    def test_no_silent_time_or_reference_correction(self):
        self.rows["odom_packets"][:, 6] = np.nan
        with self.assertRaises(ValueError):
            pair(self.rows, self.estimator, [0, 0, -0.1])
        self.rows["odom_packets"][:, 0] -= 0.08
        with self.assertRaisesRegex(ValueError, "stale"):
            pair(self.rows, self.estimator)
        r = velocity_summary(dict(**self.rows, pairing_error="missing"))
        self.assertEqual(r["pairing_error"], "missing")
        self.assertNotIn("gru_com", r)

    def test_trace_alignment_and_lock(self):
        data = pair(self.rows, self.estimator)
        self.drive["velocity"][55, 4] = 5
        self.drive["velocity"][60, 9] = -5.2
        self.drive["zero_latched"][60:] = 1
        self.drive["reply_seq"][60] = 78
        self.trace["policy"] = np.zeros(1, POLICY)
        self.trace["policy"]["seq"] = 78
        self.trace["policy"]["raw"][0, 9] = 0.25
        report, rows = trace_summary(self.trace, self.profile, data)
        self.assertEqual(report["latch_speed_excess_slots"], [9])
        self.assertEqual(report["first_speed_excess_slots"], [9])
        self.assertAlmostEqual(report["first_latch_s"], 1.2)
        self.assertAlmostEqual(report["near_latch_mps"]["odom"][0], 60)
        row = next(x for x in rows if x["slot"] == 9 and x["relative_ms"] == 0)
        self.assertEqual(row["policy_raw"], 0.25)
        self.assertAlmostEqual(row["velocity"], -5.2, places=5)
        data["tick"] += 500
        with self.assertRaisesRegex(ValueError, "matching"):
            trace_summary(self.trace, self.profile, data)
        data["tick"] -= 500
        data["state_s"] += 0.1
        with self.assertRaisesRegex(ValueError, "matching"):
            trace_summary(self.trace, self.profile, data)

    def test_user_stop_not_attributed_to_speed(self):
        result, rows = trace_summary(self.trace, self.profile)
        self.assertEqual(rows, [])
        self.assertIsNone(result["first_latch_s"])
        self.drive["zero_latched"][30:] = 1
        result, _ = trace_summary(self.trace, self.profile)
        self.assertEqual(result["latch_speed_excess_slots"], [])
        self.assertIsNone(result["first_speed_excess_s"])
