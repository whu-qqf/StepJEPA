"""Offline checks of read-only G1 adapters and diagnostic displays."""

from pathlib import Path
from types import SimpleNamespace as NS
import math
import time
import unittest
from unittest.mock import patch
import urllib.request
import urllib.error

import cv2
import numpy as np
import torch

from deploy.g1 import Q0, WYS_FROM_SDK, K64, Inference, NAMES, Head
from deploy.orin_shadow import Samples, NotReady, decode_lowstate
from deploy.monitor import LiveView, SIZE, dashboard
from deploy.joystick import Receiver, Sticks


def state():
    pr = Q0[np.argsort(WYS_FROM_SDK)]
    return NS(
        mode_pr=0,
        imu_state=NS(quaternion=[1, 0, 0, 0], gyroscope=[0] * 3),
        motor_state=[NS(q=float(x), dq=0.0) for x in pr],
    )


def mock_samples():
    # Rectified ROS pixel centers are integers. Include padding after each row.
    p = np.eye(3, 4)
    p[:, :3] = K64
    p[:2, 2] -= 0.5
    header = NS(frame_id="depth")
    z = np.full((36, 66), 1200, dtype=">u2")
    z[22, 19] = 1550
    z[35, 47] = 0
    samples = Samples()
    samples.calibrate(NS(p=p.ravel(), width=64, height=36, header=header))
    samples.append(
        samples.images,
        1.0,
        NS(
            width=64,
            height=36,
            step=132,
            header=header,
            data=z.tobytes(),
            encoding="16UC1",
            is_bigendian=True,
        ),
    )
    previous = state()
    previous.motor_state[12].q = 0.18
    samples.append(samples.joints, 0.999, previous)
    samples.append(samples.joints, 1.03, state())
    return samples


class BridgeTests(unittest.TestCase):
    def test_joint_mapping_and_synchronization(self):
        self.assertEqual(sorted(WYS_FROM_SDK), list(range(29)))
        self.assertEqual(NAMES[:3], ("left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint"))
        samples = mock_samples()
        z, now, pose, age = samples.aligned(1.031, True, "pelvis")
        self.assertAlmostEqual(age, 0.031)
        self.assertAlmostEqual(z[22, 19], 1.55, places=5)
        self.assertEqual(z[35, 47], 0)
        np.testing.assert_allclose(now.q, Q0)
        self.assertAlmostEqual(pose.q[2], 0.18)
        with self.assertRaises(NotReady):
            samples.aligned(1.151, True, "pelvis")
        with self.assertRaises(NotReady):
            samples.aligned(1.031, False, "pelvis")
        odom = NS(child_frame_id="base", twist=NS(twist=NS(linear=NS(x=0.15, y=0, z=0))))
        samples.append(samples.odometry, 1.025, odom)
        with self.assertRaises(ValueError):
            samples.aligned(1.031, False, "pelvis")
        odom.child_frame_id = "pelvis"
        self.assertEqual(samples.aligned(1.031, False, "pelvis")[1].linear[0], 0.15)
        samples.joints[-1][1].motor_state[0].dq = 0.9
        with self.assertRaises(NotReady):
            samples.aligned(1.031, True, "pelvis")

    def test_read_only_rest_check(self):
        from deploy.sdk2_state import check_rest

        weights = Path(__file__).resolve().parents[2] / "deploy/velocity.pt"
        msg = state()
        msg.imu_state.accelerometer = [0, 0, 9.81]
        samples = [(i * .02, msg) for i in range(150)]
        _, p95, residual = check_rest(samples, weights)
        self.assertLess(p95, .035)
        self.assertLess(residual, .001)
        msg.imu_state.accelerometer = [0, 0, 1.]
        with self.assertRaisesRegex(ValueError, "accelerometer"):
            check_rest(samples, weights)

    def test_estimated_velocity_without_odometry(self):
        from deploy.velocity import VelocityEstimator

        torch.set_num_threads(1)
        model = VelocityEstimator(Path(__file__).resolve().parents[2] / "deploy/velocity.pt")
        samples = mock_samples()
        with self.assertRaisesRegex(ValueError, "accelerometer"):
            samples.aligned(1.031, False, "pelvis", model)
        samples.joints[-1][1].imu_state.accelerometer = [0, 0, 9.81]
        z, now, pose, _ = samples.aligned(1.031, False, "pelvis", model)
        with self.assertRaises(NotReady):
            samples.aligned(1.032, False, "pelvis", model)
        policy = Inference("cpu", 1)
        policy.step(z, now, [0, 0, 0], pose)
        np.testing.assert_array_equal(policy.runtime._state[-1][:3], now.linear)
        np.testing.assert_array_equal(policy.runtime._previous_fpm_state[:3], now.linear)

    def test_yaw_alignment(self):
        low = state()
        low.imu_state.quaternion = [0.5**0.5, 0, 0, 0.5**0.5]
        q, t, affine = decode_lowstate(low, np.zeros(3)).geometry(Head())
        np.testing.assert_allclose(q, np.array(Head.wxyz) / np.linalg.norm(Head.wxyz), atol=1e-6)
        np.testing.assert_allclose(t, Head.xyz, atol=1e-6)
        np.testing.assert_allclose(affine, [[1, 0, 0.0039635], [0, 1, 0]], atol=1e-6)
        low.mode_pr = 1
        with self.assertRaises(ValueError):
            decode_lowstate(low, np.zeros(3))

    def test_remote(self):
        self.assertEqual(Sticks(0.1, -1, -0.09).command(), (0, 0, 0))
        self.assertEqual(Sticks(0, 1, -1).command(), (0.3, 0, 1))
        self.assertEqual(Sticks(1, 0, 1).command(), (0, -0.2, -1))
        vx, vy, wz = Sticks(-1, 1, -1).command()
        self.assertAlmostEqual(math.hypot(vx, vy), 0.3)
        self.assertLessEqual(vx, 0.3)
        self.assertLessEqual(abs(vy), 0.2)
        self.assertEqual(wz, 1)
        receiver = Receiver()
        with self.assertRaises(ValueError):
            receiver.read()
        with patch("deploy.joystick.time.monotonic", side_effect=[1.0, 1.05, 1.25]):
            receiver.receive(NS(lx=0, ly=0.55, rx=0))
            self.assertAlmostEqual(receiver.read().command()[0], 0.15)
            with self.assertRaisesRegex(ValueError, "Stale"):
                receiver.read()
        for invalid in [float("nan"), 1.1, float("inf")]:
            receiver.receive(NS(lx=invalid, ly=1, rx=0))
            with self.assertRaises(ValueError):
                receiver.read()

    def test_remote_policy_inputs(self):
        torch.set_num_threads(1)
        policy = Inference("cpu", 0)
        z, now, pose, _ = mock_samples().aligned(1.031, True, "pelvis")
        sticks = Sticks(-0.55, 0.55, 1)
        frame = policy.step(z, now, sticks.command(), pose)
        np.testing.assert_allclose(policy.runtime._state[-1][-3:], [0.15, 0.1, -1])
        np.testing.assert_allclose(policy.runtime._previous_fpm_state[9:12], [0.15, 0.1, -1])
        image = dashboard(dict(t=0.1, inference_ms=1.0, sticks=sticks, **frame), "OFFLINE")
        self.assertGreater(image.shape[0], SIZE[1])
        policy.reset()
        still = policy.step(z, now, [0] * 3, pose)
        self.assertGreater(np.max(abs(still["action"] - frame["action"])), 1e-5)

    def test_shadow_dashboard(self):
        torch.set_num_threads(1)
        policy = Inference("cpu", 1)
        z, now, pose, _ = mock_samples().aligned(1.031, True, "pelvis")
        frame = policy.step(z, now, [0] * 3, pose)
        np.testing.assert_allclose(policy.step(0.5 * z, now, [0] * 3, pose)["depth"], frame["depth"])
        policy.reset()
        np.testing.assert_allclose(policy.step(z, now, [0] * 3, pose)["action"], frame["action"])
        view = LiveView(0)
        try:
            url = f"http://127.0.0.1:{view.server.server_port}/frame.jpg"
            local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with self.assertRaises(urllib.error.HTTPError) as e:
                local.open(url, timeout=2)
            self.assertEqual(e.exception.code, 503)
            view.publish(dict(t=0.1, inference_ms=2.0, **frame), "OFFLINE")
            for _ in range(100):
                if view.latest is not None:
                    break
                time.sleep(0.01)
            with local.open(url, timeout=2) as response:
                image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), 1)
            self.assertEqual(image.shape[:2], SIZE[::-1])
        finally:
            view.close()


if __name__ == "__main__":
    unittest.main()
