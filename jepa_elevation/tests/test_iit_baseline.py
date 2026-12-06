import unittest

import torch

from jepa_elevation.iit_baseline import DeterministicTokenPool, IITWYSReconstructor, verify_upstream


class IITAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = IITWYSReconstructor(torch.linspace(-1, 1, 99), torch.ones(99) * 2,
                                         torch.linspace(-.1, .1, 693).reshape(21, 33))
        self.depth = torch.rand(2, 8, 2, 36, 64)
        self.state = torch.randn(2, 8, 99)

    def test_source_parity_and_window_reset(self):
        verify_upstream()
        self.model.eval()
        with torch.inference_mode():
            output = self.model(self.depth, self.state)
            normalized = ((self.state - self.model.state_mean) / self.model.state_std).clamp(-10, 10)
            expected = self.model.model(self.depth, normalized).refined_heightmap[:, -1, 0] + self.model.prior
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            # A previous invocation must not leak its GRU state to another sample.
            self.model(self.depth * .5, self.state + 2)
            repeated = self.model(self.depth, self.state)
            torch.testing.assert_close(output, repeated, rtol=0, atol=0)
            independent = torch.cat([self.model(d[None], s[None]) for d, s in zip(self.depth, self.state)])
            torch.testing.assert_close(output, independent, rtol=1e-4, atol=1e-6)

    def test_matched_loss_trains_all_source_components(self):
        prediction = self.model(self.depth, self.state)
        self.assertEqual(prediction.shape, (2, 21, 33))
        target = torch.full_like(prediction, .2)
        valid = torch.ones_like(target, dtype=torch.bool)
        valid[:, 0] = False
        target[:, 0] = float("nan")
        loss = (prediction - target)[valid].square().mean()
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        for name in ("depth_encoder", "proprio_encoder", "step_mlp", "memory", "rough_decoder", "refiner"):
            parameters = getattr(self.model.model, name).parameters()
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in parameters), name)
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in self.model.parameters() if p.grad is not None))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA pooling regression requires a GPU")
    def test_deterministic_cuda_pool_matches_cpu_forward_and_backward(self):
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            cpu = torch.randn(2, 3, 5, 8, requires_grad=True)
            gpu = cpu.detach().to("cuda:0").requires_grad_()
            expected = torch.nn.AdaptiveAvgPool2d((6, 8))(cpu)
            actual = DeterministicTokenPool(torch.nn.AdaptiveAvgPool2d((6, 8)))(gpu)
            weights = torch.randn_like(expected)
            (expected * weights).sum().backward()
            (actual * weights.to("cuda:0")).sum().backward()
            torch.testing.assert_close(expected, actual.cpu(), rtol=0, atol=0)
            torch.testing.assert_close(cpu.grad, gpu.grad.cpu(), rtol=0, atol=0)
        finally:
            torch.use_deterministic_algorithms(previous)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
