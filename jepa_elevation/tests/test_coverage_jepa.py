import unittest

import torch

from jepa_elevation.coverage import project_history, rotate
from jepa_elevation.data import prediction_endpoints
from jepa_elevation.jepa import PredictiveReconstructor


class CoverageTests(unittest.TestCase):
    def test_motion_compensation_partition_and_no_gt_in_fusion(self):
        local = torch.tensor([[[[-.1, 0., .2]], [[.1, 0., .2]]]])
        q = torch.tensor([[2**-.5, 0., 0., 2**-.5]])
        pos = torch.tensor([[1., 2., 3.]])
        world = rotate(q[:, None, None], local) + pos[:, None, None]
        valid = torch.ones(1, 2, 1, dtype=torch.bool)
        gt = torch.full((1, 21, 33), .2)
        gt_valid = torch.ones_like(gt, dtype=torch.bool)
        current, history, unseen, fusion, fusion_valid = project_history(world, valid, pos, q, gt, gt_valid)
        self.assertTrue(current[0, 10, 18])
        self.assertTrue(history[0, 10, 14])
        self.assertEqual(int(unseen.sum()), 691)
        self.assertTrue(((current.int()+history.int()+unseen.int()) == 1).all())
        changed = project_history(world, valid, pos, q, gt+1., gt_valid)
        torch.testing.assert_close(changed[3], fusion, equal_nan=True)
        self.assertEqual(int(changed[0].sum()+changed[1].sum()), 0)
        self.assertEqual(int(fusion_valid.sum()), 2)

    def test_latest_frame_wins_without_gt_filter(self):
        world = torch.tensor([[[[0., 0., .2]], [[0., 0., .4]]]])
        current, history, unseen, fusion, _ = project_history(world, torch.ones(1, 2, 1, dtype=torch.bool),
            torch.zeros(1, 3), torch.tensor([[1., 0., 0., 0.]]), torch.full((1, 21, 33), .2),
            torch.ones(1, 21, 33, dtype=torch.bool))
        self.assertFalse(current[0, 10, 16])
        self.assertTrue(history[0, 10, 16])
        self.assertAlmostEqual(float(fusion[0, 10, 16]), .4, places=6)


class JEPATests(unittest.TestCase):
    def test_future_target_no_grad_inference_no_future_and_ema(self):
        torch.manual_seed(2)
        model = PredictiveReconstructor(torch.zeros(99), torch.ones(99), torch.zeros(21, 33))
        torch.nn.init.normal_(model.reconstructor.decoder[-1].weight, std=.01)
        depth = torch.randn(3, 8, 2, 36, 64)
        state = torch.randn(3, 8, 99)
        future = torch.randn(3, 2, 36, 64, requires_grad=True)
        expected = model(depth, state).detach().clone()
        _, loss, target = model.training_outputs(depth, state, future)
        loss.backward()
        self.assertIsNone(future.grad)
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.reconstructor.encoder.parameters()))
        self.assertFalse(target.requires_grad)
        model.training_outputs(depth, state, future*50)
        torch.testing.assert_close(model(depth, state), expected, rtol=0, atol=0)
        old = next(model.target_encoder.parameters()).detach().clone()
        with torch.no_grad():
            next(model.reconstructor.encoder.parameters()).add_(1.)
        online = next(model.reconstructor.encoder.parameters()).detach().clone()
        model.update_teacher(.9)
        torch.testing.assert_close(next(model.target_encoder.parameters()), old*.9+online*.1)

    def test_future_supervision_cannot_cross_reset_or_invalid_rows(self):
        import numpy as np
        ep = np.array([0]*8+[1]*8)[:, None]
        valid = np.ones_like(ep, bool)
        valid[8] = False
        steps = np.arange(16)[:, None]
        ends = prediction_endpoints(ep, valid, steps, length=3, stride=2, future_steps=2)
        self.assertEqual(ends, [(4, 0), (5, 0), (13, 0)])
        for t, e in ends:
            self.assertTrue(valid[t-4:t+3, e].all())
            self.assertTrue((ep[t-4:t+3, e] == ep[t, e]).all())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
