"""Shared temporal conventions for the StepJEPA camera and proprioception."""

import torch


HISTORY_OFFSETS = (35, 30, 25, 20, 15, 10, 5, 0)
STATE_KEYS = (
    "base_lin_vel_b", "base_ang_vel_b", "projected_gravity_b", "joint_pos",
    "joint_vel", "previous_action", "velocity_command",
)


def mask_random_half(depth, *, generator=None, percent=50):
    """Mask one random horizontal or vertical strip consistently per sample."""
    batch = depth.shape[0]
    height, width = depth.shape[-2:]
    device = depth.device
    vertical = torch.rand(batch, 1, 1, device=device, generator=generator) < 0.5
    columns, rows = round(width * percent / 100), round(height * percent / 100)
    left = torch.randint(width - columns + 1, (batch, 1, 1), device=device, generator=generator)
    top = torch.randint(height - rows + 1, (batch, 1, 1), device=device, generator=generator)
    x = torch.arange(width, device=device)[None, None, :] - left
    y = torch.arange(height, device=device)[None, :, None] - top
    mask = torch.where(vertical, (x >= 0) & (x < columns), (y >= 0) & (y < rows))
    return depth.masked_fill(mask[:, None, None], 0)
