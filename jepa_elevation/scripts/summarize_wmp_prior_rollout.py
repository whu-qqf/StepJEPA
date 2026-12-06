"""Compare prior rollout and zero-image posterior updates on the same windows."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

root = Path("experiments/wmp_prior_rollout")
horizons = (3, 5, 7)


def read(path):
    return json.loads(path.read_text())


def main():
    lines = [
        "# RSSM prior during simulated depth loss", "",
        "The prior uses the last observed posterior and then advances using the action blocks alone."
        " It uses the categorical mode and receives neither depth nor current proprioception during the missing suffix."
        " The zero-image posterior baseline continues to receive proprioception."
        " Both modes use the same validation-selected height-only checkpoints and 7,408 holdout windows."
        " The missing slots are supplied by the experiment."
        " The height-only objective does not supervise the stochastic prior directly.", "",
        "MAE in cm. Gain is zero-image posterior MAE minus prior MAE, paired by training seed.", "",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (label, scene, region) in zip(axes.flat, (
        ("Whole map", None, "all"), ("Historically visible", None, "historical"),
        ("Stairs 711 boundary", "stairs_s711", "boundary"),
        ("Stairs 811 boundary", "stairs_s811", "boundary"),
    )):
        lines.extend([f"## {label}", "",
                      "| Actions | Missing slots | Zero-image posterior | Prior | Gain by seed 7 / 17 / 27 | Mean gain |",
                      "|---|---:|---:|---:|---:|---:|"])
        for group in ("full", "zero"):
            curve = [[], []]
            for slots in horizons:
                scores = []
                for seed in (7, 17, 27):
                    prior = read(root / f"{group}_{seed}_{slots}.json")
                    base_path = (root.parent / "wmp_depth_occlusion" / f"{group}_{seed}_100.json"
                                 if slots == 3 else root.parent / "wmp_occlusion_duration" / f"{group}_{seed}_{slots}.json")
                    base = read(base_path)
                    assert prior["skip_observation_slots"] == slots
                    assert base["occlude_percent"] == 100 and base.get("occlude_slots", 3) == slots
                    assert prior["checkpoint"] == base["checkpoint"]
                    assert prior["seed"] == base["seed"] == seed
                    assert prior["test_windows"] == base["test_windows"] == 7408
                    a, b = [(d["test_per_run"][scene] if scene else d["test"])[region] for d in (base, prior)]
                    assert a["cells"] == b["cells"] > 0
                    scores.append((100*a["mae_m"], 100*b["mae_m"]))
                left, right = zip(*scores)
                gains = [a-b for a,b in scores]
                curve[0].append(mean(left))
                curve[1].append(mean(right))
                individual = " / ".join(f"{g:+.2f}" for g in gains)
                lines.append(f"| {group} | {slots} | {mean(left):.2f} | {mean(right):.2f} | {individual} | {mean(gains):+.2f} |")
            for values, method in zip(curve, ("posterior", "prior")):
                ax.plot(horizons, values, marker="o", label=f"{group} actions, {method}")
        lines.append("")
        ax.set(title=label, xlabel="Missing depth slots", ylabel="MAE (cm)", xticks=horizons)
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8)
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    fig.savefig(root / "prior_comparison.pdf")


if __name__ == "__main__":
    main()
