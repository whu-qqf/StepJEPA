"""Approximate surface coverage from raw depth; no future frames allowed."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, '/workspace/watch_your_step')
from fpm.depth_geometry import backproject, inverse, rasterize, rotate


def project_history(world_points, pixel_valid, map_pos, map_quat, gt_height, gt_valid, tolerance=.05):
    """Inputs [B,T,P,...]; output partitions are relative to the supplied window.

    Ground-truth pose is an oracle for evaluation only. Ground-truth heights
    filter *labels* by surface agreement, and never enter geometric predictions.
    """
    b, t, p, _ = world_points.shape
    local = rotate(inverse(map_quat)[:, None, None], world_points-map_pos[:, None, None])
    heights, occupied = rasterize(local.reshape(b*t, p, 3), pixel_valid.reshape(b*t, p))
    heights, occupied = heights.reshape(b, t, 21, 33), occupied.reshape(b, t, 21, 33)
    surface_seen = occupied & gt_valid[:, None] & ((heights-gt_height[:, None]).abs() <= tolerance)
    current = surface_seen[:, -1]
    historical = surface_seen[:, :-1].any(1) & ~current
    unseen = gt_valid & ~current & ~historical
    # Latest observed frame wins; no ground-truth filtering or filling here.
    fused = torch.full_like(heights[:, 0], torch.nan)
    for frame in range(t):
        fused = torch.where(occupied[:, frame], heights[:, frame], fused)
    return current, historical, unseen, fused, torch.isfinite(fused)
