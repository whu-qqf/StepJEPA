"""Offline checks of the G1 LowState-only velocity estimator."""

from pathlib import Path
import unittest

import numpy as np
import torch

from deploy.g1 import DT, Q0, State, rotation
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
