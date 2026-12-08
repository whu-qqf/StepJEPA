"""Simulator-free JEPA-H inference for a 50 Hz onboard loop or saved observations."""
from collections import deque

import torch


class JepaHRuntime:
    """Accept training-order observations and return action, terrain and footholds."""

    def __init__(self, model_path, device="cpu"):
        self.device = torch.device(device)
        self.policy = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.depth = deque(maxlen=36)
        self.state = deque(maxlen=36)

    def reset(self):
        self.depth.clear()
        self.state.clear()

    def _tensor(self, value, shape):
        value = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        if tuple(value.shape) != shape or not value.isfinite().all():
            raise ValueError(f"Expected finite input with shape {shape}")
        return value

    @torch.inference_mode()
    def step(self, depth, state, fpm_state, body_to_scan, *, direct_depth=True):
        depth = self._tensor(depth, (18, 32))
        if (depth < 0).any() or (depth > 1).any():
            raise ValueError("Depth must use the Hiking normalized range [0, 1]")
        state = self._tensor(state, (99,))
        fpm_state = self._tensor(fpm_state, (70,))
        body_to_scan = self._tensor(body_to_scan, (2, 3))
        self.depth.append(depth.clone())
        self.state.append(state.clone())
        indices = [max(0, len(self.depth) - 1 - offset) for offset in range(35, -1, -5)]
        depth_window = torch.stack([self.depth[i] for i in indices])[None, :, None]
        state_window = torch.stack([self.state[i] for i in indices])[None]
        visual = depth[None, None] if direct_depth else torch.zeros_like(depth[None, None])
        action, height, feet = self.policy(
            depth_window, state_window, fpm_state[None], body_to_scan[None], visual,
        )
        if not all(value.isfinite().all() for value in (action, height, feet)):
            raise RuntimeError("JEPA-H returned non-finite outputs")
        return action[0], height[0], feet[0]
