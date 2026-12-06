"""Eight sequential Hiking observations, with all intervening control actions."""
import numpy as np
import torch
from .hiking_data import HikingDataset, OFFSETS


class WMPHikingDataset(HikingDataset):
    def __init__(self, ready, split, supervise_all_steps=False, *, include_action_blocks=True):
        super().__init__(ready, split)
        self.include_action_blocks = include_action_blocks
        self.supervise_all_steps = supervise_all_steps
        for run in self.runs:
            for field in ("action", "done", "episode_id", "sample_valid"):
                if field not in run:
                    raise ValueError(f"Missing {field}")
            # State order is checked against recorded outgoing actions globally.
            clean = ~run["done"][:-1] & (run["episode_id"][:-1] == run["episode_id"][1:])
            if not np.array_equal(run["action"][:-1][clean], run["state"][1:, :, 67:96][clean]):
                raise ValueError("Recorded state previous_action does not match action[t-1]")
        for rid, end, env in self.index:
            run = self.runs[rid]
            start = end - int(OFFSETS[0])
            if (start < 0 or not run["sample_valid"][start:end + 1, env].all()
                    or run["done"][start:end, env].any()
                    or not np.all(run["episode_id"][start:end + 1, env] == run["episode_id"][end, env])):
                raise ValueError("History or action interval crosses invalid data/reset")

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        rid, t, env = self.index[index]
        times = t - OFFSETS
        # Incoming interval [t_i-5,t_i): no action at/after current state enters.
        run = self.runs[rid]
        if self.include_action_blocks:
            incoming = np.zeros((8, 5, 29), np.float32)
            for step in range(1, 8):
                incoming[step] = run["action"][times[step] - 5:times[step], env]
            sample["incoming_actions"] = torch.from_numpy(incoming)
        sample["observation_times"] = torch.from_numpy(times.copy())
        if self.supervise_all_steps:
            sample["height_sequence"] = torch.from_numpy(run["height"][times, env])
            sample["valid_sequence"] = torch.from_numpy(run["height_valid"][times, env])
        return sample


class WMPHikingSequenceDataset(WMPHikingDataset):
    """Continuous control-step windows for IIT-style protocol."""
    def __init__(self, ready, split, length=32, supervise_all_steps=False, *, include_action_blocks=True):
        super().__init__(ready, split, supervise_all_steps=False, include_action_blocks=include_action_blocks)
        self.sequence_length = length
        self.index = []
        for rid, run in enumerate(self.runs):
            valid = run["sample_valid"]
            for env in range(valid.shape[1]):
                for end in range(length - 1, valid.shape[0]):
                    times = np.arange(end - length + 1, end + 1)
                    if (valid[times, env].all() and not run["done"][times[:-1], env].any()
                            and np.all(run["episode_id"][times, env] == run["episode_id"][end, env])):
                        self.index.append((rid, end, env))
        self.supervise_all_steps = supervise_all_steps

    def __getitem__(self, index):
        rid, end, env = self.index[index]
        run = self.runs[rid]
        times = np.arange(end - self.sequence_length + 1, end + 1)
        depth = torch.from_numpy(run["depth"][times, env, -1:, :, :].copy())
        state = torch.from_numpy(run["state"][times, env].copy())
        sample = {"depth": depth, "state": state,
                  "height": torch.from_numpy(run["height"][end, env].copy()),
                  "valid": torch.from_numpy(run["height_valid"][end, env].copy()),
                  "run_id": rid, "time": end, "env": env}
        if self.include_action_blocks:
            sample["incoming_actions"] = torch.zeros(self.sequence_length, 5, 29)
        sample["current"] = torch.zeros_like(sample["valid"])
        sample["historical"] = torch.zeros_like(sample["valid"])
        sample["unseen"] = sample["valid"].clone()
        sample["fusion_height"] = torch.zeros_like(sample["height"])
        sample["fusion_valid"] = torch.zeros_like(sample["valid"])
        return sample


def mask_depth(depth, percent, slots=3):
    """Zero a centered rectangle in the last camera frames."""
    height, width = depth.shape[-2:]
    scale = (percent / 100) ** .5
    rows, cols = round(height * scale), round(width * scale)
    top, left = (height - rows) // 2, (width - cols) // 2
    masked = depth.clone()
    masked[:, -slots:, :, top:top + rows, left:left + cols] = 0
    return masked


def mask_random_half(depth, *, generator=None, percent=50):
    """Mask a random horizontal or vertical strip consistently across a window."""
    batch = depth.shape[0]
    height, width = depth.shape[-2:]
    device = depth.device
    vertical = torch.rand(batch, 1, 1, device=device, generator=generator) < 0.5
    cols, rows = round(width * percent / 100), round(height * percent / 100)
    left = torch.randint(width - cols + 1, (batch, 1, 1), device=device, generator=generator)
    top = torch.randint(height - rows + 1, (batch, 1, 1), device=device, generator=generator)
    x = torch.arange(width, device=device)[None, None, :] - left
    y = torch.arange(height, device=device)[None, :, None] - top
    mask = torch.where(vertical, (x >= 0) & (x < cols), (y >= 0) & (y < rows))
    return depth.masked_fill(mask[:, None, None], 0)
