"""Validate Hiking preprocessing, delayed history and ground/self hit labels."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from jepa_elevation.hiking_camera import preprocess_raw_depth, verify_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    directory = args.directory.resolve()
    verify_source()
    manifest = json.loads((directory / "manifest.json").read_text())
    keys = ("depth_m", "hiking_depth_normalized", "hiking_depth_history_normalized", "hiking_delay_frames",
            "hiking_history_valid", "depth_robot_occluded", "depth_ground_hit", "episode_id", "done", "sample_valid")
    arrays = {key: [] for key in keys}
    for shard in manifest["shards"]:
        with np.load(directory / shard["file"]) as data:
            for key in keys:
                arrays[key].append(data[key])
    arrays = {key: np.concatenate(value) for key, value in arrays.items()}
    processed = arrays["hiking_depth_normalized"]
    history = arrays["hiking_depth_history_normalized"]
    times, envs = processed.shape[:2]
    assert processed.shape == (times, envs, 18, 32) and history.shape == (times, envs, 8, 18, 32)
    assert np.isfinite(processed).all() and np.isfinite(history).all()
    assert processed.min() >= 0 and processed.max() <= 1 and history.min() >= 0 and history.max() <= 1
    max_processing_error = 0.
    for start in range(0, times, 50):
        expected = preprocess_raw_depth(torch.from_numpy(arrays["depth_m"][start:start + 50])).numpy()
        max_processing_error = max(max_processing_error, float(np.max(np.abs(expected - processed[start:start + 50]))))
    max_history_error, checked = 0., 0
    delays = arrays["hiking_delay_frames"]
    offsets = np.arange(35, -1, -5)
    for t in range(times):
        for env in range(envs):
            if not arrays["hiking_history_valid"][t, env]:
                continue
            # Original term casts positive history indices to long (floor).
            lag = np.ceil(delays[t, env]).astype(int)
            source_times = t - offsets - lag
            assert source_times.min() >= 0
            assert (arrays["episode_id"][source_times, env] == arrays["episode_id"][t, env]).all()
            assert arrays["sample_valid"][source_times, env].all()
            expected = processed[source_times, env]
            max_history_error = max(max_history_error, float(np.max(np.abs(expected - history[t, env]))))
            checked += 1
    assert not np.any(arrays["depth_ground_hit"] & arrays["depth_robot_occluded"])
    valid = arrays["sample_valid"]
    report = dict(passed=max_processing_error < 2e-6 and max_history_error < 1e-6 and checked > 0,
                  frames=times * envs, processed_shape=list(processed.shape), history_shape=list(history.shape),
                  processing_max_abs_error=max_processing_error, delayed_history_max_abs_error=max_history_error,
                  checked_episode_safe_histories=checked, resets=int(arrays["done"].sum()),
                  raw_robot_occlusion_fraction=float(arrays["depth_robot_occluded"][valid].mean()),
                  cropped_robot_occlusion_fraction=float(arrays["depth_robot_occluded"][valid][:, 18:, 16:-16].mean()),
                  delay_range=[float(delays.min()), float(delays.max())],
                  note="Upstream float delay -> integer indices usually selects one older raw frame. Ground-only reference is privileged, not a model input.")
    (directory / "hiking_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Hiking camera audit failed")


if __name__ == "__main__":
    main()
