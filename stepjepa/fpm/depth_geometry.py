"""Depth geometry independent of Isaac Sim. Quaternion convention: WXYZ."""

import torch


def rotate(q, points):
    """Apply unit quaternions, with normal torch broadcasting."""
    xyz = q[..., 1:].expand_as(points)
    uv = torch.cross(xyz, points, dim=-1)
    return points + 2 * (q[..., :1] * uv + torch.cross(xyz, uv, dim=-1))


def backproject(depth, intrinsic):
    """Optical Z depth [B,H,W] -> camera FLU points [B,H*W,3].

    Isaac Lab ray-camera samples pixel centers at (column+.5, row+.5).
    Invalid points remain invalid; callers must preserve a separate mask.
    """
    b, h, w = depth.shape
    v, u = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                          torch.arange(w, device=depth.device, dtype=depth.dtype), indexing="ij")
    z = depth.reshape(b, -1)
    x = (u.reshape(1, -1) + .5 - intrinsic[:, 0, 2:3]) / intrinsic[:, 0, 0:1] * z
    y = (v.reshape(1, -1) + .5 - intrinsic[:, 1, 2:3]) / intrinsic[:, 1, 1:2] * z
    return torch.stack((z, -x, -y), dim=-1)


def yaw_quaternion(q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    zero = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw/2), zero, zero, torch.sin(yaw/2)), dim=-1)


def inverse(q):
    return q * q.new_tensor([1, -1, -1, -1])


def rasterize(points_local, valid, resolution=.05, nx=33, ny=21):
    """Nearest sample, top surface. Returns relative height and occupied mask.

    Map is centered, [B,Y,X], +X and +Y along increasing indices.
    Empty cells are NaN, never silently interpreted as terrain at zero.
    """
    b = points_local.shape[0]
    safe = torch.nan_to_num(points_local, nan=0., posinf=0., neginf=0.)
    ix = torch.round(safe[..., 0] / resolution + (nx-1)/2).long()
    iy = torch.round(safe[..., 1] / resolution + (ny-1)/2).long()
    keep = valid & torch.isfinite(points_local).all(-1) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    index = (iy * nx + ix).clamp(0, nx*ny-1)
    values = torch.where(keep, safe[..., 2], -torch.inf)
    grid = points_local.new_full((b, nx*ny), -torch.inf)
    grid.scatter_reduce_(1, index, values, reduce="amax", include_self=True)
    mask = torch.isfinite(grid)
    return torch.where(mask, grid, torch.nan).reshape(b, ny, nx), mask.reshape(b, ny, nx)
