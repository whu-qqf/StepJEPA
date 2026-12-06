"""Report matched action-block comparisons under consecutive full occlusion."""
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    root = Path("experiments/wmp_occlusion_duration")
    experiments = root.parent
    seeds = (7, 17, 27)
    durations = (0, 1, 3, 5, 7)
    records = {}
    for group in ("full", "zero"):
        for seed in seeds:
            clean = json.loads((experiments / "wmp_paired" / f"holdout_{group}_{seed}.json").read_text())
            for n in durations:
                if n == 0:
                    data = clean
                else:
                    path = (experiments / "wmp_depth_occlusion" / f"{group}_{seed}_100.json"
                            if n == 3 else root / f"{group}_{seed}_{n}.json")
                    data = json.loads(path.read_text())
                    assert data["occlude_percent"] == 100 and data.get("occlude_slots", 3) == n
                assert data["test_windows"] == 7408 and data["seed"] == seed
                assert data["checkpoint"] == clean["checkpoint"]
                for scene in clean["test_per_run"]:
                    for region, values in clean["test_per_run"][scene].items():
                        assert values["cells"] == data["test_per_run"][scene][region]["cells"]
                records[group, seed, n] = data

    matched = [item["test_per_run"] for item in records.values()]
    for scene in matched[0]:
        for region in matched[0][scene]:
            assert len({item[scene][region]["cells"] for item in matched}) == 1

    lines = [
        "# Consecutive full depth occlusion", "",
        "Each test zeros the most recent N depth slots in the original eight-slot window."
        " Slots are spaced by 0.1 s. Proprioception and height targets use the original timestamps."
        " Both models retain the previous action in proprioception. The action-block comparison uses independently trained checkpoints."
        " The region masks come from clean observations."
        " Clean and three-slot evaluations are reused from the earlier tests.", "",
        "Results use the same 7,408 windows across models. MAE is in cm. The variation shown is sample SD across three training seeds.",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, (title, scene, region) in zip(axes, [
        ("Whole map", None, "all"),
        ("Stairs 711 — boundary", "stairs_s711", "boundary"),
        ("Stairs 811 — boundary", "stairs_s811", "boundary"),
    ]):
        lines.extend(["", f"## {title}", "",
                      "| Slots masked | Full action block | Zero action block | Paired gain, seeds 7 / 17 / 27 | Mean gain |",
                      "|---:|---:|---:|---:|---:|"])
        scores = {"full": [], "zero": []}
        for n in durations:
            values = {}
            for group in scores:
                datasets = [records[group, seed, n] for seed in seeds]
                values[group] = [100 * (d["test_per_run"][scene] if scene else d["test"])[region]["mae_m"]
                                 for d in datasets]
                scores[group].append(mean(values[group]))
            gains = [z - f for z, f in zip(values["zero"], values["full"])]
            means = [f"{mean(values[g]):.3f} ± {stdev(values[g]):.3f}" for g in scores]
            paired = " / ".join(f"{x:+.3f}" for x in gains)
            lines.append(f"| {n} | {means[0]} | {means[1]} | {paired} | {mean(gains):+.3f} |")
        for group, label in (("full", "Full action block"), ("zero", "Zero action block")):
            ax.plot(durations, scores[group], marker="o", label=label)
        ax.set(title=title, xlabel="Number of most recent slots masked", ylabel="MAE (cm)", xticks=durations)
        ax.grid(alpha=.25)
    lines.extend(["", "Positive gain means zero-action MAE minus full-action MAE is above zero."])
    axes[0].legend(frameon=False, fontsize=8)
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    fig.savefig(root / "duration_comparison.pdf")


if __name__ == "__main__":
    main()
