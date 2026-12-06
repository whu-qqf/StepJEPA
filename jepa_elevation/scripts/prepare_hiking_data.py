"""Prepare delayed Hiking inputs and crop/latency/self-occlusion aware regions."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from jepa_elevation.coverage import backproject, project_history, rotate
from jepa_elevation.data import STATE_KEYS, load_split_spec
from jepa_elevation.hiking_data import image_times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require_reward", action="store_true", help="Require genuine recorded transition reward for world-model training.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    path, runs, fingerprints = load_split_spec(args.splits)
    config = dict(status="building", observation_protocol="hiking_depth_v1", runs=runs, fingerprints=fingerprints,
                  split_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), files={},
                  input="Recorded upstream normalized delayed 8x1x18x32 history, plus WYS 8x99 state at current/past stride5 times",
                  coverage="Raw cropped rays at actual delayed image timestamps; privileged poses and ground-hit mask used for evaluation only",
                  visible_definition="current means latest available delayed frame; historical means other seven input frames",
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__).resolve(), ROOT / "jepa_elevation/hiking_data.py", ROOT / "jepa_elevation/coverage.py"]})
    (args.output / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    needed = ["hiking_depth_history_normalized", "hiking_history_valid", "hiking_delay_frames", "depth_m", "depth_valid",
              "depth_ground_hit", "camera_pos_w", "camera_quat_wxyz", "intrinsics", "map_pos_w", "map_quat_wxyz",
              "height_m", "height_valid", "sample_valid", "episode_id", "action", "done", "terminated", "truncated"] + STATE_KEYS
    if args.require_reward:
        needed.append("reward")
        config["reward_alignment"] = "reward[t], done[t], terminated[t], truncated[t] describe outgoing action[t] -> state[t+1]"
    for names in runs.values():
        for name in names:
            directory = path.parent / name
            if not json.loads((directory / "hiking_audit.json").read_text())["passed"]:
                raise ValueError(f"Hiking camera audit failed: {name}")
            md = json.loads((directory / "manifest.json").read_text())
            chunks = {key: [] for key in needed}
            for shard in md["shards"]:
                with np.load(directory / shard["file"], allow_pickle=False) as data:
                    for key in needed:
                        chunks[key].append(data[key])
            a = {key: np.concatenate(value) for key, value in chunks.items()}
            if args.require_reward:
                assert np.isfinite(a["reward"]).all()
                assert a["reward"].shape == a["done"].shape
                assert np.array_equal(a["done"], a["terminated"] | a["truncated"])
            index = np.argwhere(a["hiking_history_valid"])
            t, e = index.T
            history = image_times(t, a["hiking_delay_frames"][t, e])
            assert history.min() >= 0 and (history <= t[:, None]).all()
            assert np.all(a["episode_id"][history, e[:, None]] == a["episode_id"][t, e][:, None])
            assert a["sample_valid"][history, e[:, None]].all()
            depth = torch.from_numpy(a["depth_m"][:, :, 18:, 16:48].copy())
            nt, ne, h, w = depth.shape
            intrinsics = torch.from_numpy(a["intrinsics"].copy()).reshape(-1, 3, 3)
            intrinsics[:, 0, 2] -= 16
            intrinsics[:, 1, 2] -= 18
            points = backproject(depth.reshape(-1, h, w), intrinsics)
            world = rotate(torch.from_numpy(a["camera_quat_wxyz"]).reshape(-1, 1, 4), points)
            world += torch.from_numpy(a["camera_pos_w"]).reshape(-1, 1, 3)
            world = world.reshape(nt, ne, h * w, 3)
            valid = torch.from_numpy((a["depth_ground_hit"] & a["depth_valid"])[:, :, 18:, 16:48].copy()).reshape(nt, ne, h * w)
            shape = (nt, ne, 21, 33)
            cache = {key: np.zeros(shape, bool) for key in ("current", "historical", "unseen", "fusion_valid")}
            cache["fusion_height"] = np.full(shape, np.nan, np.float32)
            for start in range(0, len(index), 32):
                ts, es = torch.from_numpy(t[start:start + 32]), torch.from_numpy(e[start:start + 32])
                source_times = torch.from_numpy(history[start:start + 32])
                result = project_history(world[source_times, es[:, None]], valid[source_times, es[:, None]],
                    torch.from_numpy(a["map_pos_w"])[ts, es], torch.from_numpy(a["map_quat_wxyz"])[ts, es],
                    torch.from_numpy(a["height_m"])[ts, es], torch.from_numpy(a["height_valid"])[ts, es])
                for key, value in zip(("current", "historical", "unseen", "fusion_height", "fusion_valid"), result):
                    cache[key][ts.numpy(), es.numpy()] = value.numpy()
            target_valid = a["height_valid"][t, e]
            assert np.array_equal(sum(cache[key][t, e].astype(int) for key in ("current", "historical", "unseen")), target_valid.astype(int))
            state = np.concatenate([a[key] for key in STATE_KEYS], axis=-1).astype(np.float32)
            assert np.isfinite(state).all()
            np.savez_compressed(args.output / f"{name}.npz", depth=a["hiking_depth_history_normalized"], state=state,
                height=np.nan_to_num(a["height_m"], nan=0.).astype(np.float32), height_valid=a["height_valid"],
                sample_valid=a["sample_valid"], hiking_history_valid=a["hiking_history_valid"],
                action=a["action"].astype(np.float32), done=a["done"].astype(bool),
                terminated=a["terminated"].astype(bool), truncated=a["truncated"].astype(bool),
                episode_id=a["episode_id"], index=index,
                **({"reward": a["reward"].astype(np.float32)} if args.require_reward else {}), **cache)
            saved = args.output / f"{name}.npz"
            config["files"][name] = dict(sha256=hashlib.sha256(saved.read_bytes()).hexdigest(), windows=len(index),
                cells={key: int(cache[key][t, e].sum()) for key in ("current", "historical", "unseen")})
            print(name, config["files"][name], flush=True)
    config["status"] = "complete"
    (args.output / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
