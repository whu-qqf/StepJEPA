"""Report depth occlusion evaluation on identical windows and target masks."""
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path("experiments/wmp_depth_occlusion")
    baseline = Path("experiments/wmp_paired")
    seeds = (7, 17, 27)
    durations = (0, 25, 50, 100)
    variants = {
        "full": "Eight slots, full actions",
        "zero": "Eight slots, zero action block",
        "latest": "Latest observation only",
        "iit": "IIT with matched actions",
    }
    regions = {"all": "Whole map", "historical": "Historically visible",
               "unseen": "Unseen", "boundary": "Terrain boundary"}
    records = {}
    for variant in variants:
        for seed in seeds:
            clean = json.loads((baseline / f"holdout_{variant}_{seed}.json").read_text())
            for slots in durations:
                result = clean if slots == 0 else json.loads((root / f"{variant}_{seed}_{slots}.json").read_text())
                assert result["seed"] == seed and result.get("freeze_slots", 0) == 0 and result.get("occlude_percent", 0) == slots
                assert result["checkpoint"] == clean["checkpoint"]
                assert result["test_windows"] == clean["test_windows"] == 7408
                for group in ("test", "test_per_run"):
                    observed = result[group]
                    reference = clean[group]
                    if group == "test":
                        observed, reference = {"all": observed}, {"all": reference}
                    assert observed.keys() == reference.keys()
                    for name in observed:
                        for region, values in observed[name].items():
                            original = reference[name][region]
                            assert values["cells"] == original["cells"]
                            if slots == 0 and original["mae_m"] is not None:
                                assert abs(values["mae_m"] - original["mae_m"]) < 1e-5
                records[variant, seed, slots] = result["test"]

    lines = [
        "# Simulated depth occlusion", "",
        "A centered zero mask covers 25%, 51.91% or 100% of each of the latest three depth slots in 7,408 holdout windows."
        " Proprioception, actions and target heights remain aligned to the original timestamps."
        " Checkpoints are evaluated as trained, without a mask indicator."
        " Region labels follow the original clean observations, including under occlusion.", "",
        "Each cell is MAE in cm, mean ± sample SD across seeds 7, 17 and 27."
        " The final column gives the mean paired increase at full occlusion relative to clean input."
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, (region, title) in zip(axes.flat, regions.items()):
        lines.extend(["", f"## {title}", "",
                      "| Model | Clean | 25% | 50% | full occlusion | Change at full occlusion |",
                      "|---|---:|---:|---:|---:|---:|"])
        for variant, label in variants.items():
            values = [[100 * records[variant, seed, slots][region]["mae_m"] for seed in seeds]
                      for slots in durations]
            averages = [mean(v) for v in values]
            delta = mean(frozen - clean for frozen, clean in zip(values[-1], values[0]))
            formatted = [f"{avg:.3f} ± {stdev(v):.3f}" for avg, v in zip(averages, values)]
            lines.append("| " + " | ".join((label, *formatted, f"{delta:+.3f}")) + " |")
            ax.plot(durations, averages, marker="o", label=label)
        ax.set(title=title, xlabel="Nominal occluded area (%)", ylabel="MAE (cm)")
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8, frameon=False)
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    fig.savefig(root / "depth_occlusion.pdf")


if __name__ == "__main__":
    main()
