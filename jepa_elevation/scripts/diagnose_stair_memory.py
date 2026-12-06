"""Evaluate pose-aligned depth memory on a recorded WYS stair trajectory."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa_elevation.coverage import backproject, project_history, rotate
from jepa_elevation.data import STATE_KEYS
from jepa_elevation.hiking_data import OFFSETS, image_times
from jepa_elevation.wmp_height import WMPHeight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    fields = {}
    keys = set(STATE_KEYS) | {
        "depth_m", "depth_ground_hit", "depth_valid", "intrinsics", "camera_pos_w",
        "camera_quat_wxyz", "map_pos_w", "map_quat_wxyz", "height_m", "height_valid",
        "hiking_delay_frames", "hiking_depth_history_normalized", "sample_valid", "done",
    }
    for path in sorted(args.trajectory.glob("shard_*.npz")):
        with np.load(path) as shard:
            for key in keys:
                fields.setdefault(key, []).append(shard[key][:, 0])
    a = {key: torch.from_numpy(np.concatenate(parts)) for key, parts in fields.items()}
    if a["done"].any():
        raise ValueError("Expected one uninterrupted trajectory")
    intrinsics = a["intrinsics"].clone()
    intrinsics[:, 0, 2] -= 16
    intrinsics[:, 1, 2] -= 18
    world = rotate(a["camera_quat_wxyz"][:, None], backproject(a["depth_m"][:, 18:, 16:48], intrinsics))
    world += a["camera_pos_w"][:, None]
    valid = (a["depth_ground_hit"] & a["depth_valid"])[:, 18:, 16:48].flatten(1)
    valid &= a["sample_valid"][:, None]
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    model = WMPHeight(saved["state_mean"], saved["state_std"], saved["prior_map"],
                      saved["action_scale"], saved["height_scale"]).eval()
    model.load_state_dict(saved)
    width = saved["prior_map"].shape[-1]
    rear = width - 17
    states = torch.cat([a[key] for key in STATE_KEYS], dim=-1)
    offsets = torch.tensor(OFFSETS)
    totals = torch.zeros(3, 5, dtype=torch.float64)
    flat_totals = torch.zeros(3, dtype=torch.float64)
    with torch.inference_mode():
        for idx in torch.arange(37, len(states)).split(8):
            depth = a["hiking_depth_history_normalized"][idx, :, None]
            body = states[idx[:, None] - offsets]
            args = (depth, body, depth.new_zeros(len(idx), 8, 5, 29)) if getattr(model, "uses_action_blocks", True) else (depth, body)
            prediction = model(*args)["height"]
            source = torch.as_tensor(image_times(idx.numpy(), a["hiking_delay_frames"][idx].numpy().reshape(-1)))
            recent = project_history(world[source], valid[source], a["map_pos_w"][idx], a["map_quat_wxyz"][idx],
                                     a["height_m"][idx], a["height_valid"][idx])
            history = (source[:, -1:] - torch.arange(100, -1, -1)).clamp_min(0)
            longer = project_history(world[history], valid[history], a["map_pos_w"][idx], a["map_quat_wxyz"][idx],
                                     a["height_m"][idx], a["height_valid"][idx])
            target = a["height_m"][idx, :, -width:][:, :, :rear]
            mask = a["height_valid"][idx, :, -width:][:, :, :rear]
            pred = prediction[:, :, :rear]
            flat = mask.all((1, 2)) & ((target.amax((1, 2)) - target.amin((1, 2))) < .005)
            flat_totals += torch.tensor([flat.sum(), (pred[flat, :, :2].mean((1, 2)) -
                                        pred[flat, :, -2:].mean((1, 2))).sum(), (pred[flat]-target[flat]).abs().sum()])
            for i, result in enumerate((None, recent, longer)):
                fused, occupied = (pred, torch.zeros_like(mask)) if result is None else [
                    v[:, :, -width:][:, :, :rear] for v in result[3:]]
                used = mask & occupied
                merged = torch.where(occupied, fused, pred)
                totals[i] += torch.tensor([
                    mask.sum(), used.sum(), (merged[mask]-target[mask]).abs().sum(),
                    (pred[used]-target[used]).abs().sum(), (merged[used]-target[used]).abs().sum(),
                ])
    results = {}
    for name, (cells, observed, error, before, after) in zip(("rssm", "eight_frames", "two_seconds"), totals.tolist()):
        results[name] = dict(rear_cells=cells, depth_covered_fraction=observed/cells, rear_mae_cm=100*error/cells,
                             observed_rssm_mae_cm=100*before/observed if observed else None,
                             observed_fused_mae_cm=100*after/observed if observed else None)
    count, slope, flat_error = flat_totals.tolist()
    output = dict(trajectory=str(args.trajectory), frames=len(states)-37, rear_columns=rear,
                  flat_frames=int(count), flat_rear_far_minus_near_cm=100*slope/count if count else None,
                  flat_rear_mae_cm=100*flat_error/(count*21*rear) if count else None, results=results,
                  inputs="Recorded raw depth, simulator camera poses and ground-ray masks. Same delayed endpoint for both histories. RSSM fills empty cells.")
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
