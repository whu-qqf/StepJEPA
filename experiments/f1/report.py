"""Paired aggregation and predeclared selection. No training metrics in the score."""

import csv
import json
import os
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from summarize import write

D = Path(os.environ["D"])
V = D / "evaluation"
MODELS = ["E0"] + [f"F1_{n}" for n in range(100, 501, 100)]
ROUTES = ["up120", "down120", "narrow_stepping_stones", "concentric_gaps"]
AXES = [
    s + "_" + j + "_joint_peak"
    for j in ("knee", "ankle_pitch", "ankle_roll")
    for s in ("left", "right")
]


def load(name, n):
    with (V / name).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n
    return rows


def val(rows, k):
    return np.array([float(r[k]) if r.get(k) else np.nan for r in rows])


def mean(rows, k, absolute=False):
    a = val(rows, k)
    if absolute:
        a = np.abs(a)
    return np.nanmean(a) if np.isfinite(a).any() else np.nan


def metrics(rows):
    hit = [r for r in rows if r.get("first_riser_ms")]
    return dict(
        n=len(rows),
        success=mean(rows, "success"),
        safe=mean(rows, "safe_guard"),
        ankle=mean(rows, "start_ankle"),
        any_start=mean(rows, "early_speed"),
        vx=mean(rows, "vx"),
        yaw_abs=mean(rows, "yaw_deg", True),
        y_abs=mean(rows, "y", True),
        stop_rms=mean(rows, "torso_stop_rms"),
        hits=len(hit),
        height_mm=np.median(val(hit, "first_height_mm")) if hit else np.nan,
        knee_after_hit=mean(hit, "knee_after_hit"),
        first_joint=json.dumps(
            Counter(r["first_joint"] for r in rows if r["first_joint"]), sort_keys=True
        ),
        **{k: val(rows, k).max() for k in AXES},
    )


def group(records, m, g, scenes):
    return [
        r for r in records if r["arm"] == m and r["guard"] == g and r["scene"] in scenes
    ]


def score(isaac, mj, m, flats):
    def balanced(records, g, scenes, k):
        return np.mean([mean(group(records, m, g, [s]), k) for s in scenes])

    moving = [s for s in flats if s != "stand"]
    up = group(isaac, m, "shadow", ["up120"])
    flat_safe = np.mean(
        [balanced(r, "strict", moving, "safe_guard") for r in (isaac, mj)]
    )
    start = np.mean([balanced(r, "shadow", moving, "start_ankle") for r in (isaac, mj)])
    errors = []
    for r in (isaac, mj):
        for s in moving:
            target = float(s.split("_")[1])
            x = group(r, m, "shadow", [s])
            errors.append(
                np.mean(
                    [
                        min(1, abs(float(t["vx"]) - target) / target)
                        if t["vx"] and t["success"] == "1"
                        else 1
                        for t in x
                    ]
                )
            )
    quality = dict(
        route_safe=balanced(isaac, "strict", ROUTES, "safe_guard"),
        route_goal=balanced(isaac, "shadow", ROUTES, "success"),
        flat_safe=flat_safe,
        track=1 - np.mean(errors),
        ankle_clean=1 - start,
        up_no_hit=np.mean(
            [int(not r["first_riser_ms"] and r["success"] == "1") for r in up]
        ),
        up_no_post_knee=np.mean(
            [int(r["knee_after_hit"] == "0" and r["success"] == "1") for r in up]
        ),
    )
    return dict(
        arm=m,
        score=float(np.dot(list(quality.values()), [35, 20, 15, 10, 10, 5, 5])),
        **quality,
    )


def main():
    isaac = load("episodes.csv", 4080)
    mj = load("mujoco.csv", 540)
    flats = sorted({r["scene"] for r in mj})
    assert len(flats) == 9
    by = []
    summaries = []
    for label, records, delays in (
        ("Isaac", isaac, [0, 5, 10, 15, 20]),
        ("MuJoCo", mj, [0, 4, 6, 8, 14]),
    ):
        for m in MODELS:
            for g in ("strict", "shadow"):
                for s in flats + ROUTES if label == "Isaac" else flats:
                    raw = group(records, m, g, [s])
                    for ms in delays:
                        x = [r for r in raw if int(r["delay_ms"]) == ms]
                        n = 1 if label == "MuJoCo" else 8 if s in ROUTES else 4
                        assert sorted(int(r.get("rep", 0)) for r in x) == list(range(n))
                        by.append(
                            dict(
                                sim=label,
                                arm=m,
                                guard=g,
                                scene=s,
                                delay_ms=ms,
                                **metrics(x),
                            )
                        )
                for tag, scenes in [("flat_move", flats[1:]), ("stand", ["stand"])] + (
                    [(s, [s]) for s in ROUTES] if label == "Isaac" else []
                ):
                    summaries.append(
                        dict(
                            sim=label,
                            arm=m,
                            guard=g,
                            scene=tag,
                            **metrics(group(records, m, g, scenes)),
                        )
                    )
    write(V / "by_delay.csv", by)
    write(V / "comparison.csv", summaries)
    scores = [score(isaac, mj, m, flats) for m in MODELS]
    assert all(np.isfinite(r["score"]) for r in scores)
    write(V / "scores.csv", scores)
    best = max(scores[1:], key=lambda r: r["score"])["arm"]
    (V / "best.txt").write_text(best + "\n")
    print(scores, best, flush=True)
    return best, scores, summaries


def report(best, scores, summaries):
    lines = [
        "# F1 控制链适应实验",
        f"按预设分数选出 **{best}**。E0 仅作基线，入选不代表通过实机安全验收。",
        "从 E0 热启动，重置标准差为 0.15，新建 Adam，学习率 5e-5，保留 WYS DR、延迟与奖励。共 500 次更新。缺少同预算的无控制链续训组，不能把变化全部归因于控制链。",
        "## 选型",
        "分数满分 100。Isaac 四路线严格无保护成功占 35，影子到达占 20。双仿真平地严格无保护跑满占 15，影子速度跟踪占 10，起步无踝超速占 10。上楼影子到达且无首阶撞击、到达且无撞后膝超速各占 5。速度项为 1 减截断相对误差，失败计零。两仿真等权，各场景等权，同分优先较早检查点。",
        "|模型|得分|路线无保护|影子到达|平地无保护|跟踪|起步无踝超速|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scores:
        lines.append(
            "|{arm}|{score:.2f}|{route_safe:.1%}|{route_goal:.1%}|{flat_safe:.1%}|{track:.1%}|{ankle_clean:.1%}|".format(
                **s
            )
        )
    lines.extend(
        [
            "## 任务结果",
            "Isaac 六模型配对评估使用 FP32 BEV，训练与原协议 14 类复测保留 BF16。Isaac 使用 5 ms 子步，回复延迟 0/5/10/15/20 ms，种子 611，平地每档 4 个初态、路线 8 个。MuJoCo 平地使用 2 ms 子步，回复延迟 0/4/6/8/14 ms，每档一个确定性初态。两侧深度延迟一帧，首阶 1.20 m。各组均使用现场增益、位置、速率和力矩预算。实测力矩用仿真反馈近似，无温度及通信故障模型。",
            "严格口径触发锁零后继续统计，硬故障停止计分。平地完成只指未跌倒且跑满协议，必须同时看无保护和实速。起步为下发前进指令后首秒，含双踝 pitch 和 roll，分母为全部回合。撞阶按第一立面脚尖实际触点计数，撞后膝超速为后续任一子步，分母为撞阶回合。训练期楼梯横向力代理不用于评估。横移、偏航为终点绝对值均值，躯干摆动为停步段水平角速度 RMS 的均值。空白表示无可用样本。",
            "|仿真|模型|场景|保护|回合|完成|无保护完成|起步踝超速|实速 m/s|横移 m|偏航 °|停步摆动 rad/s|首阶撞击数|高度中位 mm|撞后膝超速|",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summaries:
        if r["scene"] == "stand":
            continue
        lines.append(
            "|{sim}|{arm}|{scene}|{guard}|{n}|{success:.1%}|{safe:.1%}|{ankle:.1%}|{vx:.3f}|{y_abs:.3f}|{yaw_abs:.2f}|{stop_rms:.3f}|{hits}|{height_mm:.2f}|{knee_after_hit:.1%}|".format(
                **r
            )
            .replace("nan%", "")
            .replace("nan", "")
        )
    lines += [
        "## 原协议 14 类地形",
        "独立复测沿用 R2 原执行器、0 ms、0% 遮挡和每类 256 次。训练期间没有使用这批路线选型。",
        f"|地形|E0|{best}|变化 pp|",
        "|---|---:|---:|---:|",
    ]
    tables = []
    for m in ["E0", best]:
        data = json.loads((V / m / "full.json").read_text())
        weight = (
            Path(os.environ["CK"]) if m == "E0" else D / "F1" / f"stage2_{m[3:]}.pt"
        )
        assert (
            data["checkpoint_sha256"] == hashlib.sha256(weight.read_bytes()).hexdigest()
        )
        assert (
            data["groups"]["All (14)"]["total"] == 3584
            and not data["reset_queue_errors"]
        )
        tables.append({**data["statistics"], "All (14)": data["groups"]["All (14)"]})
    for k in tables[0]:
        a, b = [t[k]["success"] / t[k]["total"] for t in tables]
        lines.append(f"|{k}|{a:.2%}|{b:.2%}|{100 * (b - a):+.2f}|")
    lines.append(
        f"14 类总通过率变化 {100 * (b - a):+.2f} 个百分点。详见 comparison.csv 和 by_delay.csv 的首次超速关节分布、六轴峰值及分档对照。"
    )
    lines += [
        "## CPU FP32 导出",
        "|权重|模块|随机 TS/ORT 最大差|传感器回放最大差|Actor 4500 帧最大差|镜像最大差|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in dict.fromkeys((best, "F1_500")):
        for name, r in json.loads((V / m / "onnx_cpu/checks.json").read_text()).items():
            assert (
                r["sensor_max"] < 1e-5
                and r.get("replay_max", 0) < 1e-5
                and r.get("replay_mirror_max", 0) == 0
            )
            lines.append(
                f"|{m}|{name}|{r['ts_ort_max']:.5g}|{r['sensor_max']:.5g}|{r.get('replay_max', '')}|{r['ort_mirror_max'] if name != 'bev_sru' else '不适用'}|"
            )
    (V / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    result = main()
    if "--final" in sys.argv:
        report(*result)
