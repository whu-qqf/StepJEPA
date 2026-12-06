import unittest

import numpy as np
import torch

from jepa_elevation.hiking_data import image_times
from jepa_elevation.hiking_models import HikingBlockMasks, HikingIIT, HikingJEPA


class HikingModelTests(unittest.TestCase):
    def test_delay_indices_follow_source_cast(self):
        t = np.array([100, 100, 100])
        delay = np.array([0., .2, 1.])
        actual = image_times(t, delay)
        expected = 100 - (36 - (36 - np.arange(35, -1, -5)[None] - delay[:, None]).astype(int))
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.all(actual <= t[:, None]))

    def test_official_masks_exclude_padding_and_masked_values_cannot_leak(self):
        torch.manual_seed(9)
        model = HikingJEPA(torch.zeros(99), torch.ones(99), torch.zeros(21, 33)).eval()
        depth = torch.rand(2, 8, 1, 18, 32)
        video = model.video(depth)
        context, target = HikingBlockMasks()(2, "cpu")[0]
        self.assertTrue(bool(((context % 16) // 4 < 3).all()))
        self.assertTrue(bool(((target % 16) // 4 < 3).all()))
        self.assertFalse(bool((context[:, :, None] == target[:, None]).any()))
        changed = video.clone()
        for batch in range(2):
            for index in target[batch].tolist():
                time, row, col = index // 16, index % 16 // 4, index % 4
                changed[batch, :, time * 2:time * 2 + 2, row * 8:row * 8 + 8, col * 8:col * 8 + 8] = 50
        with torch.inference_mode():
            a = model.encoder(video, masks=context, training=True)
            b = model.encoder(changed, masks=context, training=True)
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_source_models_backward_and_frozen_teacher(self):
        torch.manual_seed(7)
        stats = (torch.zeros(99), torch.ones(99), torch.zeros(21, 33))
        depth, state = torch.rand(2, 8, 1, 18, 32), torch.randn(2, 8, 99)
        model = HikingJEPA(*stats)
        height, auxiliary, detail = model.training_outputs(depth, state, HikingBlockMasks()(2, "cpu"))
        self.assertEqual(height.shape, (2, 21, 33))
        self.assertEqual(detail["teacher"].shape, (2, 64, 384))
        ((height - .1).square().mean() + .01 * auxiliary).backward()
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.encoder.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.predictor.parameters()))
        iit = HikingIIT(*stats)
        prediction = iit(depth, state)
        self.assertEqual(prediction.shape, height.shape)
        (prediction - .1).square().mean().backward()
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in iit.model.memory.parameters()))
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in iit.parameters() if p.grad is not None))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
