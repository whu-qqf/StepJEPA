"""Compare seed-7 edge supervision against the existing height-only model."""
import json
from pathlib import Path

experiments = Path("experiments")
root = experiments / "wmp_edge_ablation"


def read(path):
    return json.loads(path.read_text())


def main():
    baseline_run = experiments / "wmp_hiking_v3/height_only"
    baseline_config = read(baseline_run / "config.json")
    edge_config = read(root / "seed7/config.json")
    for key in ("ready_manifest_sha256", "seed", "objective", "epochs", "batch_size",
                "optimizer", "architecture", "height_scale_m"):
        assert edge_config[key] == baseline_config[key], key
    assert edge_config["edge_weight"] == 0.1
    assert read(root / "seed7/results.json")["updates"] == read(baseline_run / "results.json")["updates"] == 9260
    references = {
        "clean": experiments / "wmp_paired/holdout_full_7.json",
        "zero_3": experiments / "wmp_depth_occlusion/full_7_100.json",
    }
    for slots in (3, 5, 7):
        references[f"prior_{slots}"] = experiments / f"wmp_prior_rollout/full_7_{slots}.json"
        if slots != 3:
            references[f"zero_{slots}"] = experiments / f"wmp_occlusion_duration/full_7_{slots}.json"
    lines = [
        "# Edge supervision pilot", "",
        "The seed-7 action-conditioned RSSM adds a convolutional edge head with BCE plus soft Dice,"
        " weighted by 0.1 relative to normalized height MSE. An edge cell borders a valid cell"
        " with a height difference greater than 5 cm. Checkpoints are selected on validation whole-map MAE.",
        "All evaluations use the same 7,408 holdout windows and clean-reference masks.", "",
        "| Depth condition | Region | Height only (cm) | With edge loss (cm) | Change (cm) |",
        "|---|---|---:|---:|---:|",
    ]
    for condition in ("clean", "zero_3", "zero_5", "zero_7", "prior_3", "prior_5", "prior_7"):
        baseline = read(references[condition])
        edge = read(root / f"{condition}.json")
        assert baseline["seed"] == edge["seed"] == 7
        assert baseline["test_windows"] == edge["test_windows"] == 7408
        assert Path(edge["checkpoint"]) == root / "seed7/best.pt"
        slots = int(condition.split("_")[1]) if "_" in condition else 0
        for result in (baseline, edge):
            assert result.get("freeze_slots", 0) == 0
            assert result.get("skip_observation_slots", 0) == (slots if condition.startswith("prior") else 0)
            assert result.get("occlude_percent", 0) == (100 if condition.startswith("zero") else 0)
            if condition.startswith("zero"):
                assert result.get("occlude_slots", 3) == slots
        for scene in (None, "stairs_s711", "stairs_s811"):
            a, b = [r["test"] if scene is None else r["test_per_run"][scene] for r in (baseline, edge)]
            for region in (("all", "boundary") if scene is None else ("boundary",)):
                assert a[region]["cells"] == b[region]["cells"] > 0
                x, y = [100 * r[region]["mae_m"] for r in (a, b)]
                label = f"{scene or 'all scenes'} / {region}"
                lines.append(f"| {condition} | {label} | {x:.3f} | {y:.3f} | {y-x:+.3f} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
