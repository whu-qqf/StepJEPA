"""Exercise the shared-memory boundary without ROS, DDS or a robot."""

import os
from pathlib import Path
import unittest

import numpy as np

from deploy.control import to_sdk
from deploy.errors import NotReady
from deploy.g1 import Q0
from deploy.rig import RigVelocity
from deploy.shared_sensors import (
    SharedSamples,
    SharedSensorsReader,
    SharedSensorsWriter,
    create_shared_file,
)


class SharedSensorTests(unittest.TestCase):
    def setUp(self):
        path = create_shared_file()
        self.addCleanup(os.unlink, path)
        self.writer = SharedSensorsWriter(path)
        self.addCleanup(self.writer.close)
        self.reader = SharedSensorsReader(path)
        self.addCleanup(self.reader.close)
        self.samples = SharedSamples(self.reader, expected_machine=5)

    def send(self, tick, t, machine=5):
        self.writer.write_robot(
            tick=tick,
            recv=t,
            mode_machine=machine,
            n_motor=29,
            mode_pr=0,
            q=to_sdk(Q0),
            dq=np.zeros(29),
            quat=[1, 0, 0, 0],
            gyro=np.zeros(3),
            accel=[0, 0, 9.81],
            has_accel=True,
        )

    def test_no_duplicate_or_reverse_gru_step(self):
        est = RigVelocity(Path(__file__).resolve().parents[2] / "deploy/velocity.pt")
        self.writer.write_camera(1.0, "depth", depth=np.ones((36, 64)))
        self.send(42, 1.0)
        self.samples.aligned(1.0, False, None, est)
        self.send(42, 1.015)
        self.assertEqual(self.reader.read_robot(1.0).current.recv, 1.0)
        with self.assertRaisesRegex(NotReady, "Repeated"):
            self.samples.aligned(1.015, False, None, est)
        with self.assertRaisesRegex(NotReady, "stream age"):
            self.samples.aligned(1.025, False, None, est)
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            self.send(41, 1.02)
        self.assertEqual(est.frames, 1)

    def test_rollover_and_exposure(self):
        self.send(0xFFFFFFFF, 1.0)
        self.send(0, 1.01)
        frame = self.reader.read_robot(1.002)
        self.assertEqual(frame.current.tick, 0)
        self.assertEqual(frame.pose.tick, 0xFFFFFFFF)
        with self.assertRaises(ValueError):
            self.send(1, 1.02, machine=3)
        with self.assertRaises(ValueError):
            self.send(1, 1.0)

    def test_camera_timestamp_lead_tolerance(self):
        self.send(1, 1.0)
        self.writer.write_camera(1.003, "depth", depth=np.ones((36, 64)))
        self.samples.aligned(1.0, True, None)

    def test_torso_imu_priority_and_staleness(self):
        from deploy.stand import torso_imu

        self.writer.write_camera(1.0, "depth", depth=np.ones((36, 64)))
        self.send(1, 1.0)
        self.writer.write_torso_imu(
            recv=1.0, quat=[1, 0, 0, 0], gyro=[0.1, 0.2, 0.3]
        )
        _, state, _, _ = self.samples.aligned(1.0, True, None)
        omega, gravity = torso_imu(state)
        np.testing.assert_allclose(omega, [0.1, 0.2, 0.3])
        np.testing.assert_allclose(gravity, [0, 0, -1])

        self.send(2, 1.03)
        self.writer.write_torso_imu(recv=0.9, quat=[1, 0, 0, 0], gyro=[0, 0, 0])
        with self.assertRaisesRegex(NotReady, "torso IMU"):
            self.samples.aligned(1.03, True, None)

    def test_fatal_error_is_latched(self):
        self.writer.write_robot_error(2, 5, "bad tick")
        self.send(42, 1.0)
        self.assertEqual(self.reader.read_robot(1.0).error_kind, 2)

    def test_stale_odometry(self):
        self.send(42, 1.0)
        self.writer.write_camera(1.0, "depth", depth=np.ones((36, 64)))
        self.writer.write_odom(recv=0.9, host_mono=0.9, child_frame="pelvis", linear=np.zeros(3))
        with self.assertRaisesRegex(NotReady, "stale pelvis"):
            self.samples.aligned(1.0, False, "pelvis")
