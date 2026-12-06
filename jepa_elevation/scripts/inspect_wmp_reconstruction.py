"""Plot fixed validation examples and time batch-one model inference."""
import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from train_wmp_height import WMPHeight, WMPHikingDataset, torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda:0"
    checkpoint = torch.load("experiments/wmp_hiking_v3/height_only/best.pt",
                            map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    model = WMPHeight(state["state_mean"], state["state_std"], state["prior_map"],
                      state["action_scale"], float(state["height_scale"]), device=device)
    model.to(device).load_state_dict(state)
    model.eval()
    data = WMPHikingDataset("artifacts/dreamer_hiking_ready_v2", "val")
    indices = [next(i for i, (run, _, _) in enumerate(data.index) if run == rid)
               for rid in range(len(data.runs))]
    fig, axes = plt.subplots(len(indices), 3, figsize=(8, 2.5 * len(indices)), squeeze=False,
                             layout="constrained")
    for row, index in enumerate(indices):
        sample = data[index]
        inputs = tuple(sample[k][None].to(device) for k in ("depth", "state", "incoming_actions"))
        prediction = model(*inputs)["height"][0].cpu().numpy()
        truth = sample["height"].numpy()
        mask = sample["valid"].numpy()
        low, high = truth[mask].min(), truth[mask].max()
        for ax, values, title in zip(axes[row], (truth, prediction, abs(prediction - truth)),
                                     ("Reference", "Prediction", "Absolute error")):
            error = title == "Absolute error"
            scale = dict(vmin=0, cmap="magma") if error else dict(vmin=100 * low, vmax=100 * high, cmap="terrain")
            plot = ax.imshow(np.where(mask, 100 * values, np.nan), origin="lower",
                             extent=(0, 1.65, 0, 1.05), **scale)
            ax.set(title=title, xlabel="Grid x (m)")
            fig.colorbar(plot, ax=ax, label="cm", shrink=.8)
        axes[row, 0].set_ylabel(f"{data.runs[row]['name']}\nGrid y (m)")
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "validation_reconstruction.pdf")
    fig.savefig(args.output / "validation_reconstruction.png", dpi=180)
    for _ in range(30):
        model(*inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(200):
        start = time.perf_counter()
        model(*inputs)
        torch.cuda.synchronize()
        elapsed.append(1000 * (time.perf_counter() - start))
    timing = dict(gpu=torch.cuda.get_device_name(0), batch_size=1, warmup=30, repetitions=200,
                  median_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  parameters=sum(p.numel() for p in model.parameters()),
                  scope="PyTorch inference with inputs already on GPU under shared GPU load",
                  validation_indices=indices)
    (args.output / "validation_inspection.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    main()
