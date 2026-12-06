"""Compare causal pose-aligned depth histories on the held-out WYS windows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa_elevation.coverage import backproject, inverse, rasterize, rotate
from jepa_elevation.hiking_data import image_times


def fuse(world, valid, position, quaternion):
    batch, frames, points, _ = world.shape
    local = rotate(inverse(quaternion)[:, None, None], world - position[:, None, None])
    grids, observed = rasterize(local.reshape(batch * frames, points, 3), valid.reshape(batch * frames, points))
    grids = grids.reshape(batch, frames, 21, 33)
    observed = observed.reshape_as(grids)
    time = torch.arange(frames, device=world.device)[None, :, None, None]
    latest = torch.where(observed, time, -1).amax(1, keepdim=True)
    return grids.gather(1, latest.clamp_min(0)).squeeze(1)[..., -23:], (latest.squeeze(1) >= 0)[..., -23:]


def evaluate(directory, prepared, prior, device, full_episode=False, endpoints=None, occlusion=0):
    manifest = json.loads((directory / "manifest.json").read_text())
    keys = ("depth_m", "depth_valid", "depth_ground_hit", "intrinsics", "camera_pos_w", "camera_quat_wxyz",
            "map_pos_w", "map_quat_wxyz", "sample_valid", "episode_id", "hiking_delay_frames")
    chunks = {key: [] for key in keys}
    for shard in manifest["shards"]:
        with np.load(directory / shard["file"]) as data:
            for key in keys:
                chunks[key].append(data[key])
    a = {key: torch.as_tensor(np.concatenate(parts), device=device) for key, parts in chunks.items()}
    depth = a["depth_m"][..., 18:, 16:48]
    steps, envs, rows, cols = depth.shape
    intrinsics = a["intrinsics"].reshape(-1, 3, 3).clone()
    intrinsics[:, 0, 2] -= 16
    intrinsics[:, 1, 2] -= 18
    points = backproject(depth.reshape(-1, rows, cols), intrinsics).reshape(steps, envs, rows * cols, 3)
    world = rotate(a["camera_quat_wxyz"][..., None, :], points) + a["camera_pos_w"][..., None, :]
    valid = (a["depth_valid"] & a["depth_ground_hit"])[..., 18:, 16:48].flatten(2)
    valid &= a["sample_valid"][..., None]
    with np.load(prepared) as data:
        index = torch.as_tensor(data["index"], device=device)
        target = torch.as_tensor(data["height"][..., -23:], device=device)
        target_valid = torch.as_tensor(data["height_valid"][..., -23:], device=device)
    if occlusion:
        scale = (occlusion / 100) ** .5
        h, w = round(rows * scale), round(cols * scale)
        top, left = (rows - h) // 2, (cols - w) // 2
        valid.reshape(steps, envs, rows, cols)[..., top:top+h, left:left+w] = False
    if endpoints is not None:
        index = torch.as_tensor(endpoints, device=device)
    horizon = round(2 / manifest["control_dt_s"])
    totals = torch.zeros(3 if full_episode else 2, 2, 4, device=device, dtype=torch.float64)
    episode_frames = torch.arange(steps, device=device)
    for batch in index.split(16):
        t, e = batch.T
        recent = torch.as_tensor(image_times(t.cpu().numpy(), a["hiking_delay_frames"][t, e].cpu().numpy()), device=device)
        longer = recent[:, -1:] - torch.arange(horizon, -1, -1, device=device)
        histories = [recent, longer]
        if full_episode:
            histories.append(torch.where(episode_frames <= recent[:, -1:], episode_frames, -1))
        for row, times in enumerate(histories):
            source = times.clamp_min(0)
            same_episode = a["episode_id"][source, e[:, None]] == a["episode_id"][t, e][:, None]
            usable = valid[source, e[:, None]] & (same_episode & (times >= 0))[..., None]
            fused, occupied = fuse(world[source, e[:, None]], usable, a["map_pos_w"][t, e], a["map_quat_wxyz"][t, e])
            error = (torch.where(occupied, fused, prior) - target[t, e]).abs()
            mask = target_valid[t, e]
            for column, cells in enumerate((slice(None), slice(6))):
                labeled = mask[..., cells]
                seen = occupied[..., cells] & labeled
                residual = error[..., cells]
                totals[row, column] += torch.stack((labeled.sum(), seen.sum(), residual[labeled].sum(), residual[seen].sum()))
    return len(index), totals.cpu()


def metrics(totals):
    result = {}
    for name, regions in zip(("eight_frames", "two_seconds", "full_episode"), totals.tolist()):
        result[name] = {
            region: dict(valid_cells=int(count), coverage=seen / count if count else None,
                         mae_cm=100 * error / count if count else None,
                         observed_mae_cm=100 * observed_error / seen if seen else None)
            for region, (count, seen, error, observed_error) in zip(("full", "rear"), regions)
        }
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "ready", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--full-episode", action="store_true")
    parser.add_argument("--endpoints", type=Path)
    parser.add_argument("--occlusion", type=int, choices=(0, 50), default=0)
    args = parser.parse_args()
    endpoints = json.loads(args.endpoints.read_text()) if args.endpoints else None
    prior = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]["prior_map"].to(args.device)
    runs = json.loads((args.ready / "manifest.json").read_text())["runs"]["test"]
    total = torch.zeros(3 if args.full_episode else 2, 2, 4, dtype=torch.float64)
    results = {}
    windows = 0
    for run in runs:
        count, stats = evaluate(args.raw / run, args.ready / f"{run}.npz", prior, args.device, args.full_episode, endpoints[run] if endpoints else None, args.occlusion)
        print(f"{run}: {count} windows", flush=True)
        results[run] = dict(windows=count, metrics=metrics(stats))
        total += stats
        windows += count
    payload = dict(method="local latest-observed-cell rasterization", pose="simulator truth",
                   pixel_mask="simulator ground-hit and valid depth", fill="training split mean from GRU checkpoint",
                   occlusion_percent=args.occlusion, windows=windows, overall=metrics(total), per_run=results)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
