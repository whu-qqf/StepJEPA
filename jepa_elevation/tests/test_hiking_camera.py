import unittest

import torch

from jepa_elevation.hiking_camera import COMMIT, preprocess_raw_depth, verify_source


class HikingCameraTests(unittest.TestCase):
    def test_pinned_source_and_crop_before_blur(self):
        self.assertEqual(verify_source()["commit"], COMMIT)
        raw = torch.full((2, 36, 64), 2.5)
        raw[:, 18:, 16:48] = 1.25
        output = preprocess_raw_depth(raw)
        self.assertEqual(output.shape, (2, 18, 32))
        # Cropped-away pixels must not bleed into the retained image.
        torch.testing.assert_close(output, torch.full_like(output, .5), rtol=1e-6, atol=1e-6)

    def test_clip_occurs_after_blur_and_no_double_normalization(self):
        raw = torch.zeros(1, 36, 64)
        raw[:, 27, 32] = 10.
        actual = preprocess_raw_depth(raw)
        # The source pipeline blurs 10 m before clipping, rather than clipping
        # to 2.5 m first; these yield different center and neighbor values.
        clipped_first = preprocess_raw_depth(raw.clamp(max=2.5))
        self.assertGreater(float(actual.sum()), float(clipped_first.sum()) * 2)
        self.assertTrue(bool(torch.isfinite(actual).all()))
        self.assertTrue(bool((actual >= 0).all() and (actual <= 1).all()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
