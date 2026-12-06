"""Audit recorded action alignment and sequence/cold-start observation agreement."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from jepa_elevation.dreamer_data import DreamerHikingDataset
from jepa_elevation.hiking_data import HikingDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"passed": False, "runs": {}, "sequences": {}}
    splits = json.loads((args.raw / "splits.json").read_text())["runs"]
    for role, names in splits.items():
        for name in names:
            directory = args.raw / name
            manifest = json.loads((directory / "manifest.json").read_text())
            fields = {key: [] for key in ("action", "previous_action", "reward", "done", "terminated", "truncated", "episode_id")}
            for shard in manifest["shards"]:
                with np.load(directory / shard["file"], allow_pickle=False) as data:
                    for key in fields:
                        fields[key].append(data[key])
            a = {key: np.concatenate(value) for key, value in fields.items()}
            assert np.isfinite(a["reward"]).all()
            assert a["reward"].shape == a["done"].shape
            assert np.array_equal(a["done"], a["terminated"] | a["truncated"])
            clean = ~a["done"][:-1] & (a["episode_id"][:-1] == a["episode_id"][1:])
            error = float(np.abs(a["action"][:-1][clean] - a["previous_action"][1:][clean]).max())
            assert error == 0., (name, error)
            result["runs"][name] = dict(split=role, frames=int(a["done"].size),
                reward_range=[float(a["reward"].min()), float(a["reward"].max())],
                terminated=int(a["terminated"].sum()), truncated=int(a["truncated"].sum()),
                checked_transitions=int(clean.sum()), action_alignment_max_error=error)
        sequences = DreamerHikingDataset(args.ready, role, length=16)
        windows = HikingDataset(args.ready, role)
        lookup = {item: i for i, item in enumerate(windows.index)}
        checked = 0
        for i in sorted(set([0, len(sequences) // 2, len(sequences) - 1])):
            rid, start, env = sequences.index[i]
            sample = sequences[i]
            assert sample["depth"].shape == (16, 8, 1, 18, 32)
            assert sample["state"].shape == (16, 8, 99)
            for step in (0, 15):
                reference = windows[lookup[(rid, start + step, env)]]
                for key in ("depth", "state", "height", "valid"):
                    assert torch.equal(sample[key][step], reference[key]), (role, i, step, key)
                checked += 1
        result["sequences"][role] = dict(windows=len(sequences), cold_start_windows=len(windows), exact_observation_matches=checked)
    result["passed"] = True
    result["limitation"] = "Continuation discrimination is untested if recorded trajectories contain no true terminations."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
