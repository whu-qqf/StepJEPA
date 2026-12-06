"""Audited Hiking delayed-image windows with evaluation-only surface regions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


OFFSETS = np.arange(35, -1, -5)


def image_times(time, delay):
    """Actual source frame indices after Hiking's positive-index long cast."""
    return np.asarray(time)[..., None] - OFFSETS - np.ceil(delay).astype(np.int64)[..., None]


class HikingDataset(Dataset):
    def __init__(self, ready, split, verified=None):
        self.ready, self.split = Path(ready), split
        config = verified or json.loads((self.ready / "manifest.json").read_text())
        if config["status"] != "complete" or config["observation_protocol"] != "hiking_depth_v1":
            raise ValueError("Hiking data preparation is incomplete or uses another protocol")
        self.fingerprints = config["fingerprints"]
        self.runs, self.index = [], []
        for name in config["runs"][split]:
            path = self.ready / f"{name}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != config["files"][name]["sha256"]:
                raise ValueError(f"Prepared data changed: {name}")
            with np.load(path, allow_pickle=False) as data:
                run = {key: data[key].copy() for key in data.files}
            run["name"] = name
            rid = len(self.runs)
            self.index.extend((rid, int(t), int(e)) for t, e in run["index"])
            self.runs.append(run)
        if not self.index:
            raise ValueError(f"No valid Hiking windows in {split}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        rid, t, env = self.index[index]
        run = self.runs[rid]
        sample = {
            "depth": torch.from_numpy(run["depth"][t, env, :, None].copy()),
            "state": torch.from_numpy(run["state"][t - OFFSETS, env].copy()),
            "height": torch.from_numpy(run["height"][t, env].copy()),
            "valid": torch.from_numpy(run["height_valid"][t, env].copy()),
            "run_id": rid, "time": t, "env": env,
        }
        for key in ("current", "historical", "unseen", "fusion_height", "fusion_valid"):
            sample[key] = torch.from_numpy(run[key][t, env].copy())
        return sample

    def training_statistics(self):
        if self.split != "train":
            raise ValueError("Fit statistics on the training split only")
        states = np.concatenate([run["state"][run["sample_valid"]] for run in self.runs])
        mean, std = states.mean(0), states.std(0).clip(.01)
        total, count = np.zeros((21, 33), np.float64), np.zeros((21, 33), np.int64)
        for rid, t, env in self.index:
            run = self.runs[rid]
            valid = run["height_valid"][t, env]
            total += np.where(valid, run["height"][t, env], 0)
            count += valid
        return torch.from_numpy(mean), torch.from_numpy(std), torch.from_numpy((total / np.maximum(count, 1)).astype(np.float32))
