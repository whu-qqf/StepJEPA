"""Compare the IIT WYS adapter with frozen, matched JEPA task results."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from jepa_elevation.data import SequenceDataset
from jepa_elevation.iit_baseline import IITWYSReconstructor
from jepa_elevation.official_vjepa import OfficialDepthJEPA


def report(directory, reference, device):
    directory, reference = Path(directory), Path(reference)
    config = json.loads((directory / "config.json").read_text())
    result = json.loads((directory / "results.json").read_text())
    old_config = json.loads((reference / "config.json").read_text())
    old_result = json.loads((reference / "results.json").read_text())
    if result["smoke_only"] or not result["test_evaluated"]:
        raise ValueError("Full training and held-out testing are required")
    for key in ("fingerprints", "windows", "seed", "batch_size", "epochs", "torch_version"):
        if config[key] != old_config[key]:
            raise ValueError(f"Comparison protocol mismatch: {key}")
    models = {"ViT supervised": old_result["models"]["control"]["test"],
              "ViT + JEPA": old_result["models"]["official_jepa"]["test"],
              "IIT source adapter": result["test"]}
    groups = ("all", "current", "historical", "unseen", "boundary")
    comparison = {
        "matched": ["dataset fingerprints", "held-out scenes", "8 input times over 0.7s", "99 state features",
                    "depth+validity channels", "5cm positive-height map", "training-only state statistics and prior",
                    "20 epochs / 9280 updates", "AdamW 3e-4 / weight decay .04", "validation MAE selection", "evaluation masks"],
        "differences": ["model architecture, initialization and parameter count", "JEPA has an additional latent objective",
                        "IIT adaptive pooling runs on CPU to retain strict determinism; trainable modules run on GPU"],
        "test": models, "iit_test_per_run": result["test_per_run"],
        "iit_parameters": config["trainable_parameters"], "jepa_parameters": old_config["trainable_parameters"],
        "limitation": "One-seed task baseline comparison; not an isolated JEPA-loss ablation or a reproduction of IIT native accuracy",
    }
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    lines = ["# 同条件 WYS：IIT 作者网络与 JEPA", "",
        "直接调用 IIT 固定提交网络；保留 CNN、融合 MLP、GRU 和 U-Net，实现没有复制重写。",
        "输入/输出适配、训练目标和确定性算子执行方式见 ../../docs/iit_wys_baseline.md。", "",
        f"IIT 完成 {config['epochs']} epochs、{result['updates']} 次更新，按验证全图 MAE 选择第 {result['selected_epoch']} 轮。",
        f"最佳验证 MAE：{result['best_validation_mae_m'] * 100:.3f} cm；IIT 可训练参数 {config['trainable_parameters']:,}，"
        f"JEPA 可训练参数 {old_config['trainable_parameters']:,}。", "",
        "测试 MAE（cm）：", "", "| 方法 | 全图 | 当前可见 | 历史可见 | 窗口内未见 | 边界 |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, metrics in models.items():
        lines.append("| " + name + " | " + " | ".join(f"{metrics[key]['mae_m'] * 100:.3f}" for key in groups) + " |")
    lines += ["", "IIT 分地形测试 MAE：", ""]
    for name, metrics in result["test_per_run"].items():
        lines.append(f"- {name}: {metrics['all']['mae_m'] * 100:.3f} cm")
    lines += ["", "数据指纹、窗口、状态/深度信息、地图、更新预算和测试单元数量均已核对。",
              "这是单个训练种子的任务基线比较；网络容量和 JEPA 辅助目标不同，不能单独证明 JEPA 目标的作用。",
              "IIT 的原生 Go2 测试 1.04 cm 来自另一数据分布，不应填入此表。"]
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")
    history = json.loads((directory / "history.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot([row["epoch"] for row in history], [row["validation"]["all"]["mae_m"] * 100 for row in history], label="IIT source adapter")
    for name, filename in (("ViT supervised", "control_history.json"), ("ViT + JEPA", "official_jepa_history.json")):
        previous = json.loads((reference / filename).read_text())
        axes[0].plot([row["epoch"] for row in previous], [row["validation"]["all"]["mae_m"] * 100 for row in previous], label=name)
    axes[0].set(xlabel="Epoch", ylabel="Validation MAE [cm]")
    positions = np.arange(len(groups))
    for i, (name, metrics) in enumerate(models.items()):
        axes[1].bar(positions + (i - 1) * .25, [metrics[key]["mae_m"] * 100 for key in groups], width=.25, label=name)
    axes[1].set_xticks(positions, ["All", "Current", "Historical", "Unseen", "Boundary"])
    axes[1].set(ylabel="Held-out test MAE [cm]")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(directory / "comparison.png", dpi=160)
    plt.close(fig)

    # Select by target spatial variation, independently of all model errors.
    dataset = SequenceDataset(config["splits"], "test", coverage_dir=config["coverage"])
    index = max(range(len(dataset)), key=lambda i: float(dataset.runs[dataset.index[i][0]]["height"][dataset.index[i][1], dataset.index[i][2]].std()))
    sample = dataset[index]
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)["model"]
    iit = IITWYSReconstructor(checkpoint["state_mean"], checkpoint["state_std"], checkpoint["prior"]).to(device)
    iit.load_state_dict(checkpoint)
    previous = torch.load(reference / "official_jepa.pt", map_location="cpu", weights_only=False)["model"]
    jepa = OfficialDepthJEPA(previous["state_mean"], previous["state_std"], previous["prior"], old_config["width"]).to(device)
    jepa.load_state_dict(previous)
    iit.eval()
    jepa.eval()
    with torch.inference_mode():
        depth, state = sample["depth"][None].to(device), sample["state"][None].to(device)
        a, b = iit(depth, state)[0].cpu().numpy(), jepa(depth, state)[0].cpu().numpy()
    target = np.where(sample["valid"].numpy(), sample["height"].numpy(), np.nan)
    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    images = (target, b, a, b - target, a - target)
    error_limit = max(float(np.nanmax(np.abs(images[3]))), float(np.nanmax(np.abs(images[4]))), .01)
    for i, (ax, values, title) in enumerate(zip(axes, images, ("GT [m]", "JEPA [m]", "IIT [m]", "JEPA - GT [m]", "IIT - GT [m]"))):
        options = dict(vmin=float(np.nanmin(target)), vmax=float(np.nanmax(target))) if i < 3 else dict(vmin=-error_limit, vmax=error_limit, cmap="RdBu_r")
        image = ax.imshow(values, origin="lower", **options)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, shrink=.7)
    rid, step, env = dataset.index[index]
    fig.suptitle(f"{dataset.runs[rid]['name']}, env={env}, t={step}; selected by GT variation")
    fig.tight_layout()
    fig.savefig(directory / "terrain_comparison.png", dpi=150)
    plt.close(fig)
    print(directory / "REPORT.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT / "experiments/official_depth_full_v1")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report(args.directory, args.reference, args.device)
