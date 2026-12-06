"""Summarize a completed upstream D435 training run."""

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/sensors2heightmap-isaaclab_source"))
from deploy.config import NON_FLAT_STD_THRESHOLD_M, TEST_WARMUP_STEPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    folder = args.experiment.resolve()
    model = torch.load(folder / "terrain_reconstructor.pt", map_location="cpu", weights_only=False)
    history = model["history"]
    metrics = {key: value if not isinstance(value, float) or math.isfinite(value) else None
               for key, value in model["test_metrics"].items()}
    report = {"best_epoch": model["best_epoch"], "epochs_completed": len(history),
              "best_validation": next(row for row in history if row["epoch"] == model["best_epoch"]),
              "independent_test": metrics,
              "checkpoint": str(folder / "terrain_reconstructor.pt"),
              "torchscript_export_exists": (folder / "terrain_reconstructor.ts").exists(),
              "scope": "Upstream native Go2+D435 data; no direct WYS or JEPA accuracy comparison"}
    audit = json.loads((folder / "data_audit.json").read_text())
    splits = json.loads((folder / "data_splits.json").read_text())
    baseline_map = torch.tensor(audit["constant_baseline"]["mean_map"])
    errors, non_flat = [], []
    for directory in splits["test"]:
        age = None
        for path in sorted(Path(directory).glob("chunk_*.pt")):
            chunk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if age is None:
                age = torch.full((chunk["dones"].shape[1],), -1)
            for target, done in zip(chunk["heightmaps"], chunk["dones"]):
                # Same restart and warm-up rule as upstream _predict_rollouts.
                age = torch.where(~done, age + 1, -1)
                selected = age >= TEST_WARMUP_STEPS
                if selected.any():
                    targets = target[selected]
                    errors.append((targets - baseline_map).abs().flatten(1).mean(1))
                    non_flat.append(targets.flatten(1).std(1) >= NON_FLAT_STD_THRESHOLD_M)
    errors, non_flat = torch.cat(errors), torch.cat(non_flat)
    assert len(errors) == metrics["test/samples"], "Baseline and model test frame filters disagree"
    report["constant_baseline_same_test_frames"] = {}
    for name, mask in (("all", torch.ones_like(non_flat)), ("non_flat", non_flat), ("flat", ~non_flat)):
        report["constant_baseline_same_test_frames"][name] = {
            "frames": int(mask.sum()), "mae_m": float(errors[mask].mean()) if mask.any() else None}
    (folder / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in ("train", "val"):
        ax.plot([row["epoch"] for row in history], [row[f"{name}_refined_mae_m"] * 100 for row in history], label=name)
    ax.set(xlabel="Epoch", ylabel="Refined heightmap MAE [cm]", title="Upstream D435 training")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "learning_curve.png", dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
