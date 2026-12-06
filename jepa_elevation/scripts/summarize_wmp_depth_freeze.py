"""Report depth freeze evaluation on identical windows and target masks."""
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path("experiments/wmp_depth_freeze")
    baseline = Path("experiments/wmp_paired")
    seeds = (7, 17, 27)
    durations = (0, 1, 3, 5)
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
                result = json.loads((root / f"{variant}_{seed}_{slots}.json").read_text())
                assert result["seed"] == seed and result["freeze_slots"] == slots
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
        "# Simulated depth stream freeze", "",
        "Each of 7,408 holdout windows uses the last received depth image during"
        " a simulated freeze of the final 1, 3 or 5 slots (0.1, 0.3 or 0.5 s)."
        " Proprioception, actions and target heights remain aligned to the original timestamps."
        " Checkpoints are evaluated as trained, without a freeze indicator."
        " Region labels follow the original clean observations, including during the freeze.", "",
        "Each cell is MAE in cm, mean ± sample SD across seeds 7, 17 and 27."
        " The final column gives the mean paired increase at 0.5 s relative to clean input."
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, (region, title) in zip(axes.flat, regions.items()):
        lines.extend(["", f"## {title}", "",
                      "| Model | Clean | 0.1 s | 0.3 s | 0.5 s | Change at 0.5 s |",
                      "|---|---:|---:|---:|---:|---:|"])
        for variant, label in variants.items():
            values = [[100 * records[variant, seed, slots][region]["mae_m"] for seed in seeds]
                      for slots in durations]
            averages = [mean(v) for v in values]
            delta = mean(frozen - clean for frozen, clean in zip(values[-1], values[0]))
            formatted = [f"{avg:.3f} ± {stdev(v):.3f}" for avg, v in zip(averages, values)]
            lines.append("| " + " | ".join((label, *formatted, f"{delta:+.3f}")) + " |")
            ax.plot([s / 10 for s in durations], averages, marker="o", label=label)
        ax.set(title=title, xlabel="Freeze duration (s)", ylabel="MAE (cm)")
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8, frameon=False)
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    fig.savefig(root / "depth_freeze.pdf")


if __name__ == "__main__":
    main()
