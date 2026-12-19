"""Offline checks of the G1 LowState-only velocity estimator."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from deploy.g1 import DT, Q0, State, rotation
from deploy.compare_velocity import compare
from deploy.control import to_sdk
from deploy.stand import DEFAULT
from deploy.velocity import VelocityEstimator, features

MODEL = Path(__file__).resolve().parents[2] / "deploy" / "velocity.pt"


class VelocityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.est = VelocityEstimator(MODEL)
        self.state = State(rotation([1, 0, 0, 0]), np.zeros(3), None, Q0.copy(), np.zeros(29))
        self.x = features(self.state, [0, 0, 9.81])

    def test_measurements_only(self):
        self.state.linear = np.full(3, np.nan)
        np.testing.assert_array_equal(self.x, features(self.state, [0, 0, 9.81]))
        self.assertEqual(self.x.shape, (67,))
        np.testing.assert_array_equal(self.x[9:], 0)
        for bad in (None, [0, 0], [0, 0, np.nan]):
            with self.assertRaises(ValueError):
                features(self.state, bad)

    def test_readonly_pairing(self):
        imu = SimpleNamespace(gyroscope=np.zeros(3), accelerometer=[0, 0, 9.81],
                              quaternion=[1, 0, 0, 0])
        msg = SimpleNamespace(tick=1, mode_pr=0, imu_state=imu,
                              motor_state=[SimpleNamespace(q=angle, dq=0.) for angle in to_sdk(Q0)])
        samples = [(1 + index * DT, msg) for index in range(105)]
        odometry = [(stamp - .012, 1000 + stamp, index, 0, 0)
                    for index, (stamp, _) in enumerate(samples)]
        data = compare(samples, odometry, self.est)
        np.testing.assert_array_equal(data["odom"][:, 0], np.arange(len(samples)))
        np.testing.assert_allclose(data["state_s"] - data["odom_s"], .012)
        np.testing.assert_allclose(data["features"][0], self.x)
        self.assertLess(np.linalg.norm(data["gru_com"][-1]), .035)
        for invalid in (odometry[1:], odometry[:-5], odometry[::-1]):
            with self.assertRaises(ValueError):
                compare(samples, invalid, self.est)
        with self.assertRaisesRegex(ValueError, "intervals"):
            compare(samples[:50] + samples[51:], odometry, self.est)

    def test_causal_stream_matches_training(self):
        x = np.random.default_rng(42).normal(0, 0.02, (32, 67)).astype(np.float32) + self.x
        with torch.inference_mode():
            expected = self.est.model(torch.from_numpy(x)[None])[0][0].numpy()
        actual = [self.est.step(a, k * DT) for k, a in enumerate(x)]
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        np.testing.assert_allclose(self.est.step(x[0], 1.0), actual[0], atol=1e-6)
        with self.assertRaises(ValueError):
            self.est.step(x[1], 1.0)
        self.assertIsNone(self.est.hidden)

    def test_stationary_postures(self):
        for q in (Q0, DEFAULT, np.zeros(29)):
            self.state.q = q
            self.est.reset()
            x = features(self.state, [0, 0, 9.81])
            v = np.array([self.est.step(x, k * DT) for k in range(100)])
            self.assertLess(np.linalg.norm(v[-25:], axis=-1).max(), 0.035)

    def test_com_reference(self):
        try:
            import mujoco as mj
        except ImportError:
            self.skipTest("Requires MuJoCo")
        from deploy.velocity_sim import DEFAULT_DIR, scene, com_velocity

        xml = DEFAULT_DIR / "g1.xml"
        if not xml.exists():
            self.skipTest("Requires the cached G1 model")
        m, d, _, _ = scene(xml, 0, 0.1, 0.4)
        d.qpos[3:7] = [0.5, 0.5, 0.5, 0.5]
        d.qvel[:6] = [0.4, 0.2, 0.3, -0.8, 1, 0.4]
        mj.mj_forward(m, d)
        base = rotation(d.qpos[3:7])
        jac = np.zeros((3, m.nv))
        mj.mj_jacBodyCom(m, d, jac, None, m.body("pelvis").id)
        np.testing.assert_allclose(com_velocity(m, d, base), base.inv().apply(jac @ d.qvel), atol=1e-9)
