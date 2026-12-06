"""Check collected shard integrity, time alignment and episode-safe windows (no simulator)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(directory, window=8):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Collection did not complete")
    samples, windows, resets, valid_samples = 0, 0, 0, 0
    previous = None
    streak = None
    hashes = {}
    for shard in manifest["shards"]:
        path = directory / shard["file"]
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            t, n = data["episode_id"].shape
            assert t == shard["steps"] and t*n == shard["samples"]
            assert all(data[k].shape[:2] == (t, n) for k in data.files), "Inconsistent time/env axes"
            assert data["depth_m"].shape == (t, n, 36, 64)
            assert data["height_m"].shape == (t, n, 21, 33)
            assert data["action"].shape == (t, n, 29)
            for field, mask in [("depth_m", "depth_valid"), ("height_m", "height_valid"),
                                ("projected_height_m", "projected_valid")]:
                assert np.isfinite(data[field][data[mask]]).all(), field
            for k in ["joint_pos", "joint_vel", "action", "camera_pos_w", "map_pos_w", "intrinsics"]:
                assert np.isfinite(data[k]).all(), k
            assert np.array_equal(data["done"].astype(bool), data["terminated"] | data["truncated"])
            np.testing.assert_allclose(data["depth_episode_time_s"], data["map_episode_time_s"], atol=1e-5)
            for i in range(t):
                curr = {k: data[k][i] for k in ["step", "time_s", "episode_id", "episode_step", "done"]}
                assert np.allclose(curr["time_s"], curr["step"] * manifest["control_dt_s"], atol=1e-5)
                if previous is None:
                    streak = np.zeros(n, dtype=np.int64)
                else:
                    assert np.array_equal(curr["step"], previous["step"]+1)
                    assert np.array_equal(curr["episode_id"], previous["episode_id"]+previous["done"].astype(int))
                    reset = previous["done"].astype(bool)
                    assert (curr["episode_step"][reset] == 0).all()
                    assert np.array_equal(curr["episode_step"][~reset], previous["episode_step"][~reset]+1)
                    streak = np.where(reset, 0, streak)
                usable = data["sample_valid"][i]
                assert not usable[curr["episode_step"] == 0].any(), "Reset frame must be excluded"
                if usable.any():
                    np.testing.assert_allclose(data["map_pos_w"][i][usable], data["torso_pos_w"][i][usable], atol=1e-4)
                streak = np.where(usable, streak+1, 0)
                windows += int((streak >= window).sum())
                valid_samples += int(usable.sum())
                resets += int(curr["done"].sum())
                previous = {k: v.copy() for k, v in curr.items()}
            samples += t*n
    assert samples > 0
    geometry = json.loads((directory / "validation.json").read_text())
    assert geometry["geometry_pass"], "Geometry validation failed"
    assert geometry["valid_samples"] == valid_samples
    result = {"pass": True, "samples": samples, "valid_samples": valid_samples, "resets": resets,
              "window_length": window, "episode_safe_windows": windows, "sha256": hashes}
    (directory / "dataset_audit.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("window must be positive")
    print(json.dumps(audit(args.directory, args.window), indent=2))
