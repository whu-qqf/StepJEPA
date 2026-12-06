import unittest

import torch

from jepa_elevation.dreamer_model import DreamerHeightModel, COMMIT, upstream_modules


class DreamerStyleTests(unittest.TestCase):
    def batch(self):
        return dict(depth=torch.rand(2, 6, 8, 1, 18, 32), state=torch.randn(2, 6, 8, 99),
                    action=torch.randn(2, 6, 29), done=torch.zeros(2, 6, dtype=torch.bool),
                    terminated=torch.zeros(2, 6, dtype=torch.bool), reward=torch.randn(2, 6) * .1,
                    height=torch.randn(2, 6, 21, 33) * .1, valid=torch.ones(2, 6, 21, 33, dtype=torch.bool))

    def test_real_source_and_balanced_kl_trains_prior_and_posterior(self):
        torch.manual_seed(3)
        model = DreamerHeightModel()
        networks, _ = upstream_modules()
        self.assertIs(type(model.rssm), networks.RSSM)
        batch = self.batch()
        post, prior = model.observe(batch["depth"], batch["state"], batch["action"])
        loss, _, _, _ = model.rssm.kl_loss(post, prior, free=0., dyn_scale=.5, rep_scale=.1)
        loss.mean().backward()
        for module in (model.rssm._imgs_stat_layer, model.rssm._obs_stat_layer):
            self.assertGreater(float(module.weight.grad.abs().sum()), 0.)

    def test_all_heads_get_finite_gradients(self):
        torch.manual_seed(4)
        model = DreamerHeightModel()
        batch = self.batch()
        output = model(batch["depth"], batch["state"], batch["action"], batch["done"])
        self.assertEqual(output["height"].shape, batch["height"].shape)
        loss, metrics = model.loss(output, batch)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        for module in (model.rssm, model.height_decoder, model.image_decoder, model.state_decoder,
                       model.reward_head, model.continuation_head):
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in module.parameters()))
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))

    def test_outgoing_action_cannot_leak_into_current_height(self):
        torch.manual_seed(5)
        model = DreamerHeightModel().eval()
        batch = self.batch()
        altered = batch["action"].clone()
        altered[:, 2:] += 5
        with torch.inference_mode():
            original = model(batch["depth"], batch["state"], batch["action"])["height"]
            changed = model(batch["depth"], batch["state"], altered)["height"]
        torch.testing.assert_close(original[:, :3], changed[:, :3], rtol=0, atol=0)
        self.assertGreater(float((original[:, 3:] - changed[:, 3:]).abs().max()), 1e-6)

    def test_reset_and_evaluation_are_deterministic(self):
        torch.manual_seed(6)
        model = DreamerHeightModel().eval()
        batch = self.batch()
        done = batch["done"].clone()
        done[:, 1] = True
        with torch.inference_mode():
            a = model(batch["depth"], batch["state"], batch["action"], done)["height"][:, 2:]
            b = model(batch["depth"][:, 2:], batch["state"][:, 2:], batch["action"][:, 2:])["height"]
            repeated = model(batch["depth"][:, 2:], batch["state"][:, 2:], batch["action"][:, 2:])["height"]
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(b, repeated, atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
