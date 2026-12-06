"""Plot paired seed scores on the four-scene independent evaluation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    variants = ["latest", "zero", "full", "auxiliary", "iit"]
    labels = ["Latest only", "8 slots, zero block", "8 slots, full block",
              "8 slots + auxiliary", "IIT + actions"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), layout="constrained")
    for ax, metric, title in zip(axes, ["all", "historical"], ["Whole map", "Historically visible"]):
        for seed, marker in [(7, "o"), (17, "s"), (27, "^")]:
            values = []
            for name in variants:
                result = json.loads((args.directory / f"holdout_{name}_{seed}.json").read_text())
                values.append(100 * result["test"][metric]["mae_m"])
            ax.plot(range(len(variants)), values, marker=marker, linewidth=1, label=f"Seed {seed}")
        ax.set_xticks(range(len(labels)), labels, rotation=23, ha="right")
        ax.set(title=title, ylabel="Height MAE (cm)")
        ax.grid(axis="y", alpha=.25)
    axes[1].legend(frameon=False)
    fig.savefig(args.directory / "holdout_comparison.pdf")
    fig.savefig(args.directory / "holdout_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
