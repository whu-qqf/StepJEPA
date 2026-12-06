import unittest
import numpy as np
import torch

from jepa_elevation.wmp_height import WMPHeight, upstream
from jepa_elevation.wmp_data import WMPHikingDataset


class WMPModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.model = WMPHeight(torch.zeros(99), torch.ones(99), torch.zeros(21, 33), torch.ones(29), .1)
        # Production starts at the map prior. Nonzero output weights make the
        # causality tests sensitive to the recurrent representation immediately.
        last = [layer for layer in cls.model.height_decoder.layers if isinstance(layer, torch.nn.ConvTranspose2d)][-1]
        torch.nn.init.normal_(last.weight, std=.01)

    def inputs(self):
        torch.manual_seed(19)
        return torch.rand(2, 4, 1, 18, 32), torch.randn(2, 4, 99), torch.randn(2, 4, 5, 29)

    def test_stepwise_rear_excludes_current_depth(self):
        model = WMPHeight(torch.zeros(99), torch.ones(99), torch.zeros(21, 23), torch.ones(29), .1,
                          rear_from_prior=True).eval()
        last = [layer for layer in model.height_decoder.layers if isinstance(layer, torch.nn.ConvTranspose2d)][-1]
        torch.nn.init.normal_(last.weight, std=.01)
        depth, state, actions = self.inputs()
        altered = depth.clone()
        altered[:, 2] = 1 - altered[:, 2]
        with torch.inference_mode():
            torch.manual_seed(23)
            a = model(depth, state, actions, all_heights=True)
            torch.manual_seed(23)
            b = model(altered, state, actions, all_heights=True)
            torch.testing.assert_close(a["height_sequence"][:, :2], b["height_sequence"][:, :2])
            torch.testing.assert_close(a["height_sequence"][:, 2, :, :6], b["height_sequence"][:, 2, :, :6])
            self.assertGreater(float((a["height_sequence"][:, 2, :, 6:] - b["height_sequence"][:, 2, :, 6:]).abs().max()), 0.)
            torch.manual_seed(23)
            torch.testing.assert_close(a["height"], model(depth, state, actions)["height"])

    def test_source_types_and_world_model_gradients(self):
        model = self.model.train()
        self.assertIsInstance(model.rssm, upstream().RSSM)
        depth, state, actions = self.inputs()
        batch = dict(depth=depth, state=state, height=torch.randn(2, 21, 33) * .1,
                     valid=torch.ones(2, 21, 33, dtype=torch.bool))
        output = model(depth, state, actions)
        model.zero_grad(set_to_none=True)
        loss, metrics = model.loss(output, batch)
        loss.backward()
        for module in (model.image_encoder, model.state_encoder, model.rssm._imgs_stat_layer,
                       model.rssm._obs_stat_layer, model.height_decoder, model.image_decoder, model.state_decoder):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.)
        self.assertTrue(torch.isfinite(loss))

    def test_stream_sequence_equivalence_and_input_immutability(self):
        model = self.model.eval()
        depth, state, actions = self.inputs()
        originals = [x.clone() for x in (depth, state, actions)]
        with torch.no_grad():
            post, prior = model.observe(depth, state, actions)
            carry = None
            for t in range(4):
                carry, _ = model.observe_step(depth[:, t], state[:, t], actions[:, t], carry)
                for key in carry:
                    torch.testing.assert_close(carry[key], post[key][:, t], rtol=1e-4, atol=1e-5)
            again, _ = model.observe(depth, state, actions)
            for key in post:
                self.assertTrue(torch.equal(post[key], again[key]))
        for original, after in zip(originals, (depth, state, actions)):
            self.assertTrue(torch.equal(original, after))

    def test_future_causality_and_partial_reset(self):
        model = self.model.eval()
        depth, state, actions = self.inputs()
        with torch.no_grad():
            post, _ = model.observe(depth, state, actions)
            changed = actions.clone()
            changed[:, 3] += 50
            other, _ = model.observe(depth, state, changed)
            for key in post:
                self.assertTrue(torch.equal(post[key][:, :3], other[key][:, :3]))
            self.assertFalse(torch.equal(post["deter"][:, 3], other["deter"][:, 3]))
            old = {key: value[:, 1].clone() for key, value in post.items()}
            saved = {key: value.clone() for key, value in old.items()}
            reset, _ = model.observe_step(depth[:, 2], state[:, 2], actions[:, 2], old, torch.tensor([1., 0.]))
            fresh, _ = model.observe_step(depth[:1, 2], state[:1, 2], actions[:1, 2])
            for key in reset:
                torch.testing.assert_close(reset[key][:1], fresh[key], rtol=1e-4, atol=1e-5)
                self.assertTrue(torch.equal(old[key], saved[key]))


class WMPDataTests(unittest.TestCase):
    def test_exact_action_intervals_and_same_observation_budget(self):
        dataset = object.__new__(WMPHikingDataset)
        dataset.include_action_blocks = True
        dataset.supervise_all_steps = True
        t = 40
        action = np.arange(50 * 29, dtype=np.float32).reshape(50, 1, 29)
        run = dict(depth=np.zeros((50, 1, 8, 18, 32), np.float32),
                   state=np.zeros((50, 1, 99), np.float32), height=np.zeros((50, 1, 21, 33), np.float32),
                   height_valid=np.ones((50, 1, 21, 33), bool), action=action)
        for key in ("current", "historical", "unseen", "fusion_valid"):
            run[key] = np.zeros((50, 1, 21, 33), bool)
        run["height"][:, 0] = np.arange(50)[:, None, None]
        run["fusion_height"] = run["height"].copy()
        dataset.runs, dataset.index = [run], [(0, t, 0)]
        sample = dataset[0]
        self.assertEqual(sample["depth"].shape, (8, 1, 18, 32))
        torch.testing.assert_close(sample["height_sequence"][:, 0, 0], sample["observation_times"].float())
        torch.testing.assert_close(sample["height_sequence"][-1], sample["height"])
        self.assertFalse(sample["incoming_actions"][0].any())
        for i, end in enumerate(sample["observation_times"][1:], 1):
            np.testing.assert_array_equal(sample["incoming_actions"][i], action[int(end) - 5:int(end), 0])
        before = sample["incoming_actions"].clone()
        run["action"][t:] = -999
        self.assertTrue(torch.equal(before, dataset[0]["incoming_actions"]))


if __name__ == "__main__":
    unittest.main()
