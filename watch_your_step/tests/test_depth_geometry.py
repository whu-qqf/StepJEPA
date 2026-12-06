import unittest

import torch

from fpm.depth_geometry import backproject, inverse, rasterize, rotate, yaw_quaternion


class GeometryTests(unittest.TestCase):
    def test_optical_depth_and_pixel_centers(self):
        depth = torch.tensor([[[2., 2.], [2., float('nan')]]])
        k = torch.tensor([[[2., 0., 1.], [0., 2., 1.], [0., 0., 1.]]])
        points = backproject(depth, k)
        torch.testing.assert_close(points[0, :3], torch.tensor([[2., .5, .5], [2., -.5, .5], [2., .5, -.5]]))
        self.assertTrue(torch.isnan(points[0, 3]).all())
        # A 90-degree yaw takes forward camera X to world Y.
        q = torch.tensor([[[2**-.5, 0., 0., 2**-.5]]])
        world = rotate(q, points)
        torch.testing.assert_close(world[0, 0], torch.tensor([-.5, 2., .5]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(rotate(inverse(q), world)[0, :3], points[0, :3])

    def test_raster_axes_bounds_invalid_and_top_surface(self):
        points = torch.tensor([[[.1, -.05, .2], [.1, -.05, .3], [20., 0., 9.],
                                [0., 0., float('nan')], [0., 0., 5.]]])
        height, valid = rasterize(points, torch.tensor([[True, True, True, True, False]]))
        self.assertEqual(int(valid.sum()), 1)
        self.assertAlmostEqual(height[0, 9, 18].item(), .3, places=6)
        self.assertTrue(torch.isnan(height[0, 10, 16]))

    def test_yaw_extraction(self):
        # Pure roll must leave the map grid yaw unchanged.
        q = torch.tensor([[2**-.5, 2**-.5, 0., 0.]])
        torch.testing.assert_close(yaw_quaternion(q), torch.tensor([[1., 0., 0., 0.]]))


if __name__ == '__main__':
    unittest.main()
