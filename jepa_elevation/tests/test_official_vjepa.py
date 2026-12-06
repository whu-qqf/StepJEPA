import unittest

import torch

from jepa_elevation.official_vjepa import (DepthBlockMasks, OfficialDepthJEPA, UPSTREAM_COMMIT,
    context_distance_weights, verify_upstream)
from app.vjepa_2_1.models.utils.masks_dist import compute_mask_distance


class OfficialImplementationTests(unittest.TestCase):
    def test_real_upstream_imports_and_nonpadding_masks(self):
        self.assertEqual(verify_upstream(), UPSTREAM_COMMIT)
        torch.manual_seed(4)
        masks = DepthBlockMasks()(2, 'cpu')
        self.assertEqual(len(masks), 2)
        for context, target in masks:
            for indices in [context, target]:
                self.assertTrue(((indices%64)//8 < 5).all())
                self.assertTrue(((indices >= 0) & (indices < 256)).all())
            self.assertFalse((context[:, :, None] == target[:, None]).any())
            expected = compute_mask_distance([[target]], [[context]], 8, False)[0][0].reciprocal()
            torch.testing.assert_close(context_distance_weights(context, target), expected)

    def test_masked_patches_cannot_leak_through_context_encoder(self):
        torch.manual_seed(9)
        model = OfficialDepthJEPA(torch.zeros(99), torch.ones(99), torch.zeros(21, 33)).eval()
        self.assertEqual(type(model.encoder).__module__, 'app.vjepa_2_1.models.vision_transformer')
        self.assertEqual(type(model.predictor).__module__, 'app.vjepa_2_1.models.predictor')
        depth = torch.randn(2, 8, 2, 36, 64)
        video = model.video(depth)
        context, target = DepthBlockMasks()(2, 'cpu')[0]
        modified = video.clone()
        for batch in range(2):
            for index in target[batch].tolist():
                t, row, col = index//64, (index%64)//8, index%8
                modified[batch, :, t*2:t*2+2, row*8:row*8+8, col*8:col*8+8] = 50.
        with torch.no_grad():
            reference = model.encoder(video, masks=context, training=True)
            changed = model.encoder(modified, masks=context, training=True)
            torch.testing.assert_close(changed, reference, rtol=0, atol=0)
            self.assertGreater((model.target_encoder(modified)-model.target_encoder(video)).abs().max().item(), .001)

    def test_dense_deep_targets_and_backward(self):
        torch.manual_seed(12)
        model = OfficialDepthJEPA(torch.zeros(99), torch.ones(99), torch.zeros(21, 33))
        depth = torch.rand(2, 8, 2, 36, 64)
        state = torch.randn(2, 8, 99)
        prediction, loss, info = model.training_outputs(depth, state, DepthBlockMasks()(2, 'cpu'))
        self.assertEqual(prediction.shape, (2, 21, 33))
        self.assertEqual(info['teacher'].shape, (2, 256, 384))
        self.assertFalse(info['teacher'].requires_grad)
        ((prediction-.2).square().mean()+.01*loss).backward()
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        for module in [model.encoder, model.predictor, model.height_head, model.state_to_context]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        self.assertTrue(torch.isfinite(loss))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
