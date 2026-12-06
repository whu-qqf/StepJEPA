"""Summarize the native IIT closed-loop runs and their source trace files."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def main():
    folder = Path(__file__).resolve().parents[1] / "artifacts/iit_native"
    rows = list(csv.DictReader((folder / "closed_loop_1000.csv").open()))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    summary = {"scope": "Author Go2+L2 native task; not WYS or a paper benchmark", "runs": []}
    for row in rows:
        mode = row["heightmap"]
        trace = torch.load(folder / f"trace_{mode}_1000.pt", map_location="cpu", weights_only=False)
        errors = trace["abs_ground_error"].float().mean((1, 2)) * 1000
        speed = trace["forward_velocity"].abs().mean(1)
        block = 25
        length = errors.numel() // block * block
        times = (torch.arange(length // block) * block + block / 2) * 0.02
        axes[0].plot(times, errors[:length].reshape(-1, block).mean(1), label=f"Policy input: {mode}")
        axes[1].plot(times, speed[:length].reshape(-1, block).mean(1), label=f"Policy input: {mode}")
        distances = trace["forward_velocity"].abs().sum(0) * 0.02
        summary["runs"].append({**row,
            "mean_abs_body_forward_velocity_m_s": float(speed.mean()),
            "abs_body_forward_travel_range_m": [float(distances.min()), float(distances.max())],
            "nonfinite_error_count": int((~torch.isfinite(errors)).sum()),
            "trace_dones": int(trace["dones"].sum()),
        })
    axes[0].set_ylabel("Reconstructor MAE [mm]")
    axes[1].set_ylabel("Mean absolute forward speed [m/s]")
    axes[1].set_xlabel("Simulated time per robot [s]")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle("IIT native Go2 + L2, 16 environments, seed 7 (0.5 s means)")
    fig.tight_layout()
    fig.savefig(folder / "closed_loop_comparison.png", dpi=160)
    plt.close(fig)
    (folder / "closed_loop_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    depth_path = folder.parent / "iit_depth_smoke/chunk_000.pt"
    if depth_path.exists():
        data = torch.load(depth_path, map_location="cpu", weights_only=False)
        depth = data["depth_data"].flatten(0, 1).float()[:, 0]
        targets = data["heightmaps"].flatten(0, 1)[:, 0]
        order = targets.flatten(1).std(1).argsort()
        selected = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
        fig, axes = plt.subplots(3, 2, figsize=(9, 8))
        for row, index in enumerate(selected):
            im = axes[row, 0].imshow(depth[index], vmin=0, vmax=2, cmap="viridis")
            axes[row, 0].set_title(f"D435 depth [m], frame {index // 8}, env {index % 8}")
            fig.colorbar(im, ax=axes[row, 0])
            im = axes[row, 1].imshow(targets[index], cmap="viridis")
            axes[row, 1].set_title("Ground truth policy height scan [m]")
            fig.colorbar(im, ax=axes[row, 1])
            for ax in axes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle("Author D435 collection: examples by target spatial variation")
        fig.tight_layout()
        fig.savefig(folder / "depth_collection_examples.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
