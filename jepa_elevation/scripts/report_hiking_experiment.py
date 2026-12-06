"""Report matched results from the new Hiking camera experiment."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def report(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    if result["smoke_only"] or not result["test_evaluated"]:
        raise ValueError("Only full training runs can be reported")
    models = result["models"]
    reference = next(iter(models.values()))
    for name, values in models.items():
        assert values["updates"] == reference["updates"], name
        for region, metric in values["test"].items():
            assert metric["cells"] == reference["test"][region]["cells"], (name, region)
    groups = ("all", "current", "historical", "unseen", "boundary")
    labels = dict(control="ViT supervised", jepa="ViT + JEPA", iit="IIT source adapter")
    lines = ["# Hiking 相机配置：同条件高程重建结果", "",
        f"输入为作者实际处理并延迟的 8×1×18×32 深度历史；输出 21×33、5 cm 网格。训练种子 {config['seed']}，"
        f"每组 {config['epochs']} epochs、{reference['updates']} 次更新，按验证全图 MAE 选模。", "",
        "测试 MAE（cm）：", "", "| 方法 | 全图 | 最新可用帧可见 | 历史可见 | 窗口内未见 | 边界 |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, values in models.items():
        lines.append("| " + labels[name] + " | " + " | ".join(f"{values['test'][key]['mae_m'] * 100:.3f}" for key in groups) + " |")
    lines += ["", "分地形测试：", "", "| 方法 | 场景 | 全图 MAE（cm） |", "|---|---|---:|"]
    for name, values in models.items():
        for run, metrics in values["test_per_run"].items():
            lines.append(f"| {labels[name]} | {run} | {metrics['all']['mae_m'] * 100:.3f} |")
    lines += ["", "三组共用数据指纹、输入信息、训练统计量、更新预算和评估单元，已核对。",
              "可见性标签使用原始裁剪深度、实际延迟时刻和 privileged 几何信息；这些几何字段不输入模型。",
              "仅一个训练种子；JEPA 与 control 共享初始参数，可以比较辅助目标，IIT 还存在架构与容量差异。",
              "本次数据与旧相机实验不同，不直接将旧 MAE 混入本表。"]
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    positions = np.arange(len(groups))
    for i, (name, values) in enumerate(models.items()):
        history = json.loads((folder / f"{name}_history.json").read_text())
        axes[0].plot([row["epoch"] for row in history], [row["validation"]["all"]["mae_m"] * 100 for row in history], label=labels[name])
        axes[1].bar(positions + (i - 1) * .25, [values["test"][key]["mae_m"] * 100 for key in groups], width=.25, label=labels[name])
    axes[0].set(xlabel="Epoch", ylabel="Validation MAE [cm]")
    axes[1].set_xticks(positions, ["All", "Latest", "Historical", "Unseen", "Boundary"])
    axes[1].set(ylabel="Held-out test MAE [cm]")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)
    print(folder / "REPORT.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
