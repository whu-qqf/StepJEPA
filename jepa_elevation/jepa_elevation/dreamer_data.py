"""Sequence loader for a Dreamer-style RSSM on audited Hiking data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class DreamerHikingDataset(Dataset):
    def __init__(self, ready, split, length=32, stride=1, require_reward=True):
        if length < 2 or stride != 1:
            raise ValueError("World-model training requires length>=2, stride=1 so no actions are skipped")
        self.ready, self.split, self.length, self.stride = Path(ready), split, length, stride
        manifest = json.loads((self.ready / "manifest.json").read_text())
        if manifest["status"] != "complete":
            raise ValueError("Prepared Hiking data are incomplete")
        self.runs, self.index = [], []
        for name in manifest["runs"][split]:
            path = self.ready / f"{name}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][name]["sha256"]:
                raise ValueError(f"Prepared data changed: {name}")
            with np.load(path, allow_pickle=False) as data:
                run = {key: data[key].copy() for key in data.files}
            for key in ("action", "done", "terminated", "truncated", "episode_id", "hiking_history_valid"):
                if key not in run:
                    raise ValueError(f"{name} lacks {key}; collect real rewards and prepare with --require_reward")
            if require_reward and "reward" not in run:
                raise ValueError(f"{name} lacks reward")
            if ("reward" in run and not np.isfinite(run["reward"]).all()) or not np.array_equal(run["done"], run["terminated"] | run["truncated"]):
                raise ValueError(f"Invalid transition labels: {name}")
            run["name"] = name
            rid = len(self.runs)
            self.runs.append(run)
            if "hiking_history_valid" not in run:
                raise ValueError("Prepared Dreamer data lack hiking_history_valid; rerun prepare_hiking_data.py")
            valid = run["hiking_history_valid"]
            done = run["done"]
            for env in range(valid.shape[1]):
                for start in range(0, valid.shape[0] - (length - 1) * stride, stride):
                    end = start + (length - 1) * stride
                    times = np.arange(start, end + 1, stride)
                    if (valid[times, env].all() and not done[times[:-1], env].any()
                            and (run["episode_id"][times, env] == run["episode_id"][start, env]).all()):
                        self.index.append((rid, start, env))
        if not self.index:
            raise ValueError(f"No Dreamer sequences in {split}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        rid, start, env = self.index[idx]
        run = self.runs[rid]
        times = start + np.arange(self.length) * self.stride
        state_times = times[:, None] - np.arange(35, -1, -5)[None]
        if state_times.min() < 0:
            raise ValueError("Dreamer sequence starts before the state history")
        return {
            "depth": torch.from_numpy(run["depth"][times, env, :, None].copy()),
            "state": torch.from_numpy(run["state"][state_times, env].copy()),
            "action": torch.from_numpy(run["action"][times, env].copy()),
            "done": torch.from_numpy(run["done"][times, env].copy()),
            **({"reward": torch.from_numpy(run["reward"][times, env].copy())} if "reward" in run else {}),
            "terminated": torch.from_numpy(run["terminated"][times, env].copy()),
            "truncated": torch.from_numpy(run["truncated"][times, env].copy()),
            "height": torch.from_numpy(run["height"][times, env].copy()),
            "valid": torch.from_numpy(run["height_valid"][times, env].copy()),
        }
