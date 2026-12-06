"""Summarize independent holdout scores across matched training seeds."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    seeds = (7, 17, 27)
    variants = ("full", "zero", "auxiliary", "latest", "iit")
    rows = []
    for variant in variants:
        for seed in seeds:
            path = args.directory / f"holdout_{variant}_{seed}.json"
            result = json.loads(path.read_text())
            if result["seed"] != seed:
                raise ValueError(f"Wrong training seed in {path}")
            rows.append((variant, result))
    reference = rows[0][1]
    for _, result in rows:
        if result["test_windows"] != reference["test_windows"] or {
            key: value["cells"] for key, value in result["test"].items()
        } != {key: value["cells"] for key, value in reference["test"].items()}:
            raise ValueError("Evaluation sample counts differ")
    metrics = ("all", "current", "historical", "unseen", "boundary")
    lines = ["# Independent Hiking holdout", "",
             f"{reference['test_windows']} windows. MAE in cm, mean ± sample SD across training seeds 7, 17 and 27.", "",
             "| Variant | " + " | ".join(metrics) + " |",
             "|---|" + "---:|" * len(metrics)]
    scores = {}
    for variant in variants:
        results = [result for name, result in rows if name == variant]
        scores[variant] = {metric: [100 * r["test"][metric]["mae_m"] for r in results]
                           for metric in metrics}
        cells = [f"{mean(v):.3f} ± {stdev(v):.3f}" for v in scores[variant].values()]
        lines.append("| " + " | ".join((variant, *cells)) + " |")
    lines.extend(["", "Paired differences in seed order. Negative values favor the first variant.", "",
                  "| Comparison | All | Historical |", "|---|---|---|"])
    for first, second in (("full", "zero"), ("zero", "latest"), ("auxiliary", "full"), ("full", "iit")):
        columns = [", ".join(f"{a-b:+.3f}" for a, b in zip(scores[first][key], scores[second][key]))
                   for key in ("all", "historical")]
        lines.append("| " + " | ".join((f"{first} − {second}", *columns)) + " |")
    scenes = tuple(reference["test_per_run"])
    lines.extend(["", "Whole-map MAE by scene (cm, mean across training seeds).", "",
                  "| Variant | " + " | ".join(scenes) + " |",
                  "|---|" + "---:|" * len(scenes)])
    for variant in variants:
        results = [result for name, result in rows if name == variant]
        if any(set(r["test_per_run"]) != set(scenes) for r in results):
            raise ValueError("Evaluation scenes differ")
        cells = [f"{mean(100 * r['test_per_run'][scene]['all']['mae_m'] for r in results):.3f}"
                 for scene in scenes]
        lines.append("| " + " | ".join((variant, *cells)) + " |")
    (args.directory / "holdout_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
