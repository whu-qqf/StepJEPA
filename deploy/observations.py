"""Prepare observations from synchronized, training-order G1 state and depth."""
import torch
from torch.nn import functional as F


def hiking_depth(raw_metres):
    """Apply the training crop and filter to calibrated 36-by-64 optical depth."""
    depth = torch.as_tensor(raw_metres, dtype=torch.float32)
    if depth.shape != (36, 64) or not depth.isfinite().all() or (depth < 0).any():
        raise ValueError("Expected finite, nonnegative 36x64 optical depth in metres")
    crop = depth[18:, 16:-16]
    axis = torch.arange(-1, 2, device=depth.device, dtype=depth.dtype)
    kernel = (-axis.square() / 2).exp()
    kernel = kernel / kernel.sum()
    padded = F.pad(crop[None, None], (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, torch.outer(kernel, kernel)[None, None])[0, 0].clamp(0, 2.5) / 2.5


def pack_states(linear, angular, gravity, position, velocity, previous_action,
                command, default_position, default_velocity):
    """Build the separate student and FPM states from policy-order joints."""
    sizes = (3, 3, 3, 29, 29, 29, 3, 29, 29)
    values = (linear, angular, gravity, position, velocity, previous_action,
              command, default_position, default_velocity)
    tensors = [torch.as_tensor(x, dtype=torch.float32) for x in values]
    if any(x.shape != (n,) or not x.isfinite().all() for x, n in zip(tensors, sizes)):
        raise ValueError("Invalid G1 state or joint defaults")
    lin, ang, grav, pos, vel, action, cmd, q0, dq0 = tensors
    return (
        torch.cat((lin, ang, grav, pos, vel, action, cmd)),
        torch.cat((lin, ang, grav, cmd, pos - q0, vel - dq0)),
    )
