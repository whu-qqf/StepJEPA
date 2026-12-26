"""Prepare observations from synchronized, training-order G1 state and depth."""
import numpy as np
import torch
from torch.nn import functional as F


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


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


def hiking_depth_np(raw_metres):
    """NumPy equivalent of hiking_depth for the CUDA deployment path."""
    depth = np.asarray(_as_numpy(raw_metres), dtype=np.float32)
    if depth.shape != (36, 64) or not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("Expected finite, nonnegative 36x64 optical depth in metres")
    crop = depth[18:, 16:-16]
    axis = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    kernel = np.exp(-(axis * axis) / 2.0)
    kernel = (kernel / kernel.sum()).astype(np.float32)
    padded = np.pad(crop, 1, mode="reflect")
    rows = kernel[0] * padded[:, :-2] + kernel[1] * padded[:, 1:-1] + kernel[2] * padded[:, 2:]
    filtered = kernel[0] * rows[:-2, :] + kernel[1] * rows[1:-1, :] + kernel[2] * rows[2:, :]
    return np.ascontiguousarray(np.clip(filtered, 0.0, 2.5) / 2.5, dtype=np.float32)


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


def pack_states_np(linear, angular, gravity, position, velocity, previous_action,
                   command, default_position, default_velocity):
    """NumPy equivalent of pack_states for the CUDA deployment path."""
    sizes = (3, 3, 3, 29, 29, 29, 3, 29, 29)
    values = (linear, angular, gravity, position, velocity, previous_action,
              command, default_position, default_velocity)
    arrays = [np.asarray(_as_numpy(x), dtype=np.float32) for x in values]
    for x, n in zip(arrays, sizes):
        if x.shape != (n,) or not np.isfinite(x).all():
            raise ValueError("Invalid G1 state or joint defaults")
    lin, ang, grav, pos, vel, action, cmd, q0, dq0 = arrays
    return (
        np.ascontiguousarray(np.concatenate((lin, ang, grav, pos, vel, action, cmd))),
        np.ascontiguousarray(np.concatenate((lin, ang, grav, cmd, pos - q0, vel - dq0))),
    )
