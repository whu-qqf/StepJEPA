"""Check upstream D435 recordings and the exact upstream sequence split."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/sensors2heightmap-isaaclab_source"
sys.path[:0] = [str(SOURCE / "train"), str(SOURCE)]
from terrain_reconstruction_mlp import NON_FLAT_STD_THRESHOLD_M, SequenceTerrainReconstructionDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = args.experiment.resolve()
    config = json.loads((folder / "config.json").read_text())
    paths = json.loads((folder / "data_splits.json").read_text())
    assert not (set(config["train_seeds"]) & set(config["test_seeds"]))
    counts = {name: dict(frames=0, non_flat=0, edge_frames=0, resets=0, valid_depth_pixels=0, depth_pixels=0)
              for name in ("train", "validation", "test")}
    files = []
    gate = config["coverage_gate"]
    failures = []
    for role in ("train", "test"):
        for directory, expected_seed in zip(paths[role], config[f"{role}_seeds"]):
            first_step = 0
            for path in sorted(Path(directory).glob("chunk_*.pt")):
                chunk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                md = chunk["metadata"]
                assert md["seed"] == expected_seed and md["sensor_model"] == "realsense_d435"
                assert md["first_step"] == first_step and md["num_envs"] == config["num_envs"]
                assert md["commands"] == "forward" and md["sensor_errors"] == {"noise": True}
                depth, target = chunk["depth_data"], chunk["heightmaps"]
                steps, envs = depth.shape[:2]
                assert depth.shape[2:] == (1, 60, 106) and target.shape == (steps, envs, 1, 11, 11)
                assert chunk["proprio"].shape == (steps, envs, 150)
                assert all(bool(torch.isfinite(chunk[key]).all()) for key in ("depth_data", "heightmaps", "proprio"))
                assert float(depth.min()) >= 0 and float(depth.max()) <= 2.0
                non_flat = target.flatten(2).std(2) >= NON_FLAT_STD_THRESHOLD_M
                edge = ((target.diff(dim=-1).abs() > 0.04).flatten(2).any(2)
                        | (target.diff(dim=-2).abs() > 0.04).flatten(2).any(2))
                for name in (("train", "validation") if role == "train" else ("test",)):
                    mask = torch.ones(envs, dtype=torch.bool) if role == "test" else torch.arange(envs) % 5 == 4
                    if name == "train":
                        mask = ~mask
                    count = counts[name]
                    count["frames"] += steps * int(mask.sum())
                    count["non_flat"] += int(non_flat[:, mask].sum())
                    count["edge_frames"] += int(edge[:, mask].sum())
                    count["resets"] += int(chunk["dones"][:, mask].sum())
                    selected = depth[:, mask]
                    count["valid_depth_pixels"] += int((selected > 0).sum())
                    count["depth_pixels"] += selected.numel()
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    while block := handle.read(8 * 1024 * 1024):
                        digest.update(block)
                files.append({"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size})
                first_step += steps
            assert first_step == config["steps_per_seed"], (directory, first_step)
            print(f"Checked {directory}: {first_step} steps", flush=True)
    for name, count in counts.items():
        count["non_flat_fraction"] = count["non_flat"] / max(count["frames"], 1)
        count["edge_fraction"] = count["edge_frames"] / max(count["frames"], 1)
        count["valid_depth_fraction"] = count["valid_depth_pixels"] / max(count["depth_pixels"], 1)
        if count["non_flat_fraction"] < gate["minimum_non_flat_fraction"] or count["non_flat"] < gate["minimum_non_flat_frames"]:
            failures.append(f"Insufficient non-flat coverage in {name}")
    dataset = SequenceTerrainReconstructionDataset(paths["train"], config["training"]["segment_length"])
    validation = (dataset.env_ids % 5 == 4).nonzero().flatten()
    training = (dataset.env_ids % 5 != 4).nonzero().flatten()
    maximum = config["training"]["max_val_samples"]
    if maximum and len(validation) > maximum:
        selected = torch.randperm(len(validation), generator=torch.Generator().manual_seed(0))[:maximum]
        validation = validation[selected.sort().values]
    val_non_flat = dataset.heightmaps[validation].flatten(1).std(1) >= NON_FLAT_STD_THRESHOLD_M
    if int(val_non_flat.sum()) < gate["minimum_sampled_validation_non_flat_segments"]:
        failures.append("Upstream sampled validation has too few non-flat segment endpoints")
    baseline_map = dataset.heightmaps[training].mean(0)
    baseline = {"source": "Mean endpoint map from upstream training sequences, validation excluded",
                "mean_map": baseline_map.tolist(), "independent_test": {}}
    errors, flags = [], []
    for directory in paths["test"]:
        for path in sorted(Path(directory).glob("chunk_*.pt")):
            target = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["heightmaps"]
            errors.append((target - baseline_map).abs().flatten(2).mean(2).flatten())
            flags.append((target.flatten(2).std(2) >= NON_FLAT_STD_THRESHOLD_M).flatten())
    errors, flags = torch.cat(errors), torch.cat(flags)
    for name, mask in (("all", torch.ones_like(flags)), ("non_flat", flags), ("flat", ~flags)):
        baseline["independent_test"][name] = {"frames": int(mask.sum()),
            "mae_m": float(errors[mask].mean()) if mask.any() else None}
    report = {"passed": not failures, "failures": failures,
              "non_flat_definition": f"Spatial target standard deviation >= {NON_FLAT_STD_THRESHOLD_M} m (upstream)",
              "frame_counts": counts, "source_training_segments": len(training),
              "sampled_validation_segments": len(validation),
              "sampled_validation_non_flat_endpoints": int(val_non_flat.sum()),
              "constant_baseline": baseline, "files": files,
              "baseline_scope": "All collected test frames; upstream final model metrics apply a warm-up filter"}
    (folder / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("files", "constant_baseline")}, indent=2), flush=True)
    if failures:
        raise SystemExit("Dataset coverage gate failed; training has not started")


if __name__ == "__main__":
    main()
