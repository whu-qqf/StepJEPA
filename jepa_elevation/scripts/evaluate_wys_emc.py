"""Replay WYS depth into the upstream Elevation Mapping CuPy core."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/elevation_mapping_cupy_source/elevation_mapping_cupy"
sys.path[:0] = [str(ROOT), str(SOURCE / "script")]
from evaluate_wys_geometry import metrics
from jepa_elevation.coverage import backproject
from jepa_elevation.hiking_data import image_times


def rotation(quaternion):
    return Rotation.from_quat(quaternion[..., [1, 2, 3, 0]]).as_matrix().astype(np.float32)


def replay(directory, prepared, prior, settings, mapper, cp, endpoints=None, occlusion=0, on_map=None, hiking_depth=False, *, pixel_mask=None):
    manifest = json.loads((directory / "manifest.json").read_text())
    fields = ("depth_m", "intrinsics", "depth_valid", "depth_ground_hit", "camera_pos_w", "camera_quat_wxyz",
              "map_pos_w", "map_quat_wxyz", "sample_valid", "episode_id", "hiking_delay_frames")
    if hiking_depth:
        fields += ("hiking_depth_normalized",)
    chunks = {key: [] for key in fields}
    for entry in manifest["shards"]:
        with np.load(directory / entry["file"]) as data:
            for key in fields:
                chunks[key].append(data[key])
    raw = {key: np.concatenate(values) for key, values in chunks.items()}
    depth = raw["depth_m"][..., 18:, 16:48]
    if hiking_depth:
        depth = raw["hiking_depth_normalized"] * 2.5
    steps, envs, rows, cols = depth.shape
    intrinsics = raw["intrinsics"].reshape(-1, 3, 3).copy()
    intrinsics[:, 0, 2] -= 16
    intrinsics[:, 1, 2] -= 18
    points = backproject(torch.from_numpy(depth.reshape(-1, rows, cols)), torch.from_numpy(intrinsics))
    points = points.numpy().reshape(steps, envs, rows * cols, 3)
    valid = raw["depth_valid"] & raw["depth_ground_hit"]
    valid = valid[..., 18:, 16:48].reshape(steps, envs, -1)
    if hiking_depth:
        valid &= (np.isfinite(depth) & (depth > 0) & (depth < 2.5)).reshape(steps, envs, -1)
    camera_rotation = rotation(raw["camera_quat_wxyz"].reshape(-1, 4)).reshape(steps, envs, 3, 3)
    map_rotation = rotation(raw["map_quat_wxyz"].reshape(-1, 4)).reshape(steps, envs, 3, 3)
    y, x = np.meshgrid(np.arange(-10, 11), np.arange(-6, 17), indexing="ij")
    grid = np.stack((x, y, np.zeros_like(x)), axis=-1) * settings.resolution
    with np.load(prepared) as data:
        index, height, labels = data["index"], data["height"][..., -23:], data["height_valid"][..., -23:]
    if occlusion:
        scale = (occlusion / 100) ** .5
        h, w = round(rows * scale), round(cols * scale)
        top, left = (rows - h) // 2, (cols - w) // 2
        valid.reshape(steps, envs, rows, cols)[..., top:top+h, left:left+w] = False
    if pixel_mask is not None:
        valid &= pixel_mask.reshape(1, 1, -1)
    if endpoints is not None:
        index = np.asarray(endpoints)
    totals = np.zeros((2, 4))
    for env in np.unique(index[:, 1]):
        mapper.clear()
        cursor, episode = -1, None
        for step in np.sort(index[index[:, 1] == env, 0]):
            current = raw["episode_id"][step, env]
            endpoint = int(image_times(step, raw["hiking_delay_frames"][step, env])[-1])
            if current != episode:
                mapper.clear()
                episode = current
                cursor = int(np.flatnonzero(raw["episode_id"][:, env] == current)[0]) - 1
            if endpoint < cursor:
                raise ValueError("Camera timestamp moved backwards")
            for frame in range(cursor + 1, endpoint + 1):
                mask = valid[frame, env]
                if not raw["sample_valid"][frame, env] or not mask.any():
                    continue
                mapper.move_to(raw["map_pos_w"][frame, env], map_rotation[frame, env])
                mapper.update_time()
                mapper.update_variance()
                mapper.input_pointcloud(points[frame, env, mask], ["x", "y", "z"],
                                        camera_rotation[frame, env], raw["camera_pos_w"][frame, env], 0., 0.)
            cursor = endpoint
            position = raw["map_pos_w"][step, env]
            world = grid @ map_rotation[step, env].T + position
            relative = world[..., :2] - cp.asnumpy(mapper.center[:2])
            indices = np.floor(relative / settings.resolution + settings.cell_n / 2).astype(int) - 1
            layer = cp.asnumpy(mapper.get_elevation())
            ix, iy = indices[..., 0], indices[..., 1]
            inside = (ix >= 0) & (ix < layer.shape[0]) & (iy >= 0) & (iy < layer.shape[1])
            estimate = np.full(ix.shape, np.nan, dtype=np.float32)
            estimate[inside] = layer[ix[inside], iy[inside]] - position[2]
            if on_map is not None:
                on_map(step, env, estimate)
            occupied = np.isfinite(estimate)
            error = np.abs(np.where(occupied, estimate, prior) - height[step, env])
            for row, region in enumerate((slice(None), slice(6))):
                labeled = labels[step, env, :, region]
                observed = occupied[:, region] & labeled
                residual = error[:, region]
                totals[row] += labeled.sum(), observed.sum(), residual[labeled].sum(), residual[observed].sum()
    return len(index), totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "ready", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--run")
    parser.add_argument("--endpoints", type=Path)
    parser.add_argument("--occlusion", type=int, choices=(0, 50), default=0)
    args = parser.parse_args()
    endpoints = json.loads(args.endpoints.read_text()) if args.endpoints else None
    import cupy as cp
    from elevation_mapping_cupy.elevation_mapping import ElevationMap
    from elevation_mapping_cupy.parameter import Parameter

    config = SOURCE / "config/core"
    settings = Parameter(resolution=.05, map_length=4.05, use_chainer=False,
                         weight_file=str(config / "weights.dat"), plugin_config_file=str(config / "plugin_config.yaml"))
    settings.update()
    mapper = ElevationMap(settings)
    prior = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]["prior_map"].numpy()
    runs = json.loads((args.ready / "manifest.json").read_text())["runs"]["test"]
    if args.run:
        runs = [run for run in runs if run == args.run]
        if not runs:
            parser.error("--run must name a held-out WYS recording")
    results, windows, total = {}, 0, np.zeros((2, 4))
    for run in runs:
        count, stats = replay(args.raw / run, args.ready / f"{run}.npz", prior, settings, mapper, cp, endpoints[run] if endpoints else None, args.occlusion)
        results[run] = dict(windows=count, metrics=metrics(stats[None])["eight_frames"])
        windows += count
        total += stats
        print(run, results[run], flush=True)
    payload = dict(method="EMC causal episode replay", pose="simulator truth", pixel_mask="simulator ground-hit and valid depth",
                   fill="training split mean", map_length_m=settings.map_length, resolution_m=settings.resolution,
                   occlusion_percent=args.occlusion, windows=windows, overall=metrics(total[None])["eight_frames"], per_run=results)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
