import unittest

import torch

from jepa_elevation.dpl_baseline import DPLStyleReconstructor


class DPLBaselineTests(unittest.TestCase):
    def test_shapes_training_gradients_and_no_label_input(self):
        torch.manual_seed(11)
        model = DPLStyleReconstructor(torch.zeros(99), torch.ones(99), torch.zeros(21, 33))
        # Activate initially zero residual heads to exercise gradient routes.
        torch.nn.init.normal_(model.rough_decoder[-1].weight, std=.01)
        torch.nn.init.normal_(model.refiner.output.weight, std=.01)
        torch.nn.init.normal_(model.refiner.bottleneck.film.weight, std=.01)
        depth, state = torch.rand(2, 8, 2, 36, 64), torch.rand(2, 8, 99)
        rough, refined = model.training_outputs(depth, state)
        self.assertEqual(rough.shape, (2, 21, 33))
        self.assertEqual(refined.shape, rough.shape)
        valid = torch.ones_like(rough, dtype=torch.bool)
        loss, mse, l1 = model.supervised_loss(rough, refined, torch.full_like(rough, .3), valid)
        torch.testing.assert_close(loss, mse+l1)
        loss.backward()
        for module in [model.depth_encoder, model.state_encoder, model.cross_attention,
                       model.memory, model.rough_decoder, model.depth_condition, model.refiner]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()), type(module).__name__)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_conditional_refiner_uses_depth_latent(self):
        model = DPLStyleReconstructor(torch.zeros(99), torch.ones(99), torch.zeros(21, 33))
        torch.nn.init.normal_(model.refiner.output.weight, std=.1)
        torch.nn.init.normal_(model.refiner.bottleneck.film.weight, std=.1)
        rough = torch.rand(2, 21, 33)
        a = model.refiner(rough, torch.zeros(2, 128))
        b = model.refiner(rough, torch.ones(2, 128))
        self.assertGreater((a-b).abs().max().item(), .001)

    def test_invalid_labels_are_excluded(self):
        rough = torch.tensor([[[1., float('nan')]]])
        refined = torch.tensor([[[2., float('nan')]]])
        gt = torch.tensor([[[0., float('nan')]]])
        total, mse, l1 = DPLStyleReconstructor.supervised_loss(rough, refined, gt, torch.tensor([[[True, False]]]))
        self.assertEqual(total.item(), 3.)
        self.assertEqual(mse.item(), 1.)
        self.assertEqual(l1.item(), 2.)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
