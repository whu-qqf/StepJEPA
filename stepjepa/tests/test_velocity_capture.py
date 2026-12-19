"""Offline checks of numeric sensor storage and timing reports."""

import unittest
import weakref
from types import SimpleNamespace

import numpy as np

from deploy.compare_velocity import CaptureBuffer, sensor_rows
from deploy.sdk2_state import decode_record
from deploy.velocity_audit import velocity_summary


def message(i):
    values = np.r_[1, 0, 0, 0, np.arange(90) / 1000 + i / 100, 0, 0, 9.81]
    return decode_record(f"SJ2 1 {i} 5 " + " ".join(map(str, values)))[1]


class VelocityCaptureTests(unittest.TestCase):
    def test_legacy_feature_parity(self):
        buf = CaptureBuffer(3)
        expected = []
        packets = []
        for i in range(110):
            t = 1 + i * 0.02001
            msg = message(i)
            buf.state(t, msg)
            expected.append((t, msg))
            buf.state(t + 0.001, message(i + 500))
            v = SimpleNamespace(x=i, y=-1, z=0.2)
            a = SimpleNamespace(x=0, y=0.2, z=0.3)
            h = SimpleNamespace(sec=i, nanosec=6000)
            odom = SimpleNamespace(
                child_frame_id="test",
                header=SimpleNamespace(stamp=h),
                twist=SimpleNamespace(twist=SimpleNamespace(angular=a, linear=v)),
            )
            buf.odometry(t - 0.01, t + 10, odom, "test")
            packets.append((t - 0.01, i + 6000 * 1e-9, i, -1, 0.2, t + 10, 0, 0.2, 0.3))
        # Exclude initial wait and last callback, retain the pre-window odometry.
        used, od = buf.finish(expected[2][0], expected[108][0])
        actual = sensor_rows(used, od)
        legacy = sensor_rows(expected[2:108], packets)
        for key in legacy:
            np.testing.assert_array_equal(actual[key], legacy[key])
        self.assertFalse(buf.samples.dtype.hasobject)
        self.assertFalse(buf.odom.dtype.hasobject)
        with self.assertRaisesRegex(ValueError, "Expected pelvis"):
            buf.odometry(1, 2, odom, "pelvis")

    def test_message_lifetime_and_capacity(self):
        buf = CaptureBuffer(120)
        msg = message(1)
        ref = weakref.ref(msg.imu_state.accelerometer)
        buf.state(0, msg)
        del msg
        self.assertIsNone(ref())
        buf.states = len(buf.samples)
        with self.assertRaises(BufferError):
            buf.state(1, message(2))

    def test_gap_and_gc_are_reported_even_on_pair_failure(self):
        data = dict(
            state_s=np.array([1.0, 1.02, 1.14, 1.141]),
            capture_window_s=np.array([1.0, 1.15]),
            native_timing=np.array(
                [[1.0, 1.001, 4294967294], [1.02, 1.025, 4294967295], [1.14, 1.141, 0]]
            ),
            odom_packets=np.array(
                [
                    [0.01, 10.0, 0, 0, 0, 660.0, 0, 0, 0],
                    [1.01, 11.0, 0, 0, 0, 661.0, 0, 0, 0],
                    [1.14, 11.02, 0, 0, 0, 661.13, 0, 0, 0],
                ]
            ),
            gc_events=np.array([[2, 1.01, 1.13]]),
            gc_enabled=True,
            gc_events_dropped=0,
            pairing_error="failed",
        )
        r = velocity_summary(data)
        self.assertEqual(r["invalid_intervals"], 2)
        self.assertEqual(r["timing"]["gen2_count"], 1)
        gaps = r["timing"]["longest_intervals"]
        self.assertEqual(gaps["native"]["tick_delta"], 1)
        self.assertAlmostEqual(gaps["native"]["gc_overlap_ms"], 110)
        self.assertAlmostEqual(gaps["odom"]["duration_ms"], 130)
        self.assertAlmostEqual(r["callback_minus_header_deviation_ms"]["max"], 110)
        data["gc_events"] = np.empty((0, 3))
        self.assertEqual(velocity_summary(data)["timing"]["max_gc_pause_ms"], 0)
