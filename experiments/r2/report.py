"""Matched B-chain metrics on valid 5 ms ticks; reuse historical F1 episode definitions."""

import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from summarize import summarize, write
from joint_report import JointReport

joints = JointReport()

D = Path(__file__).resolve().parents[3]
preview = "--preview" in sys.argv
probe = "--wall-probe" in sys.argv
base = D / "probe_r1_sw1416" if probe else D
V = base / ("tmp/review" if preview else "evaluation")
tables = defaultdict(list)
pools = defaultdict(list)
durations = defaultdict(list)


def percentile(x, p=50):
    return float(np.percentile(x, p)) if len(x) else np.nan


def process(folder):
    meta = json.loads((folder / "meta.json").read_text())
    start = len(tables["episodes"])
    summarize(folder, tables)
    rows = tables["episodes"][start:]
    assert len(rows) == len(meta["rows"])
    traces = np.load(folder / "trace.npy", mmap_mode="r")
    dq = np.load(folder / "dq.npy", mmap_mode="r")
    for i, row in enumerate(rows):
        scene, _, delay, strict, rep = meta["rows"][i]
        arm = meta["labels"][i * len(meta["labels"]) // len(rows)]
        guard = ("shadow", "strict")[strict]
        key = dict(scene=scene, arm=arm, delay_ms=5 * delay, guard=guard, rep=rep)
        assert all(row[k] == v for k, v in key.items()) and row["rate_clip"] == 0
        n = row["ticks"]
        d = dict(zip(meta["channels"], traces[i, :n].T))
        joints.include(key, d, dq[i, :n], row, meta["names"])
        row.update(
            impulse_Ns=float((d["impulse_l"] + d["impulse_r"]).sum())
            if scene == "up120"
            else np.nan,
            support_points=d["support_points"].sum(),
            stance_points=d["stance_points"].sum(),
        )
        row["sole_fraction"] = (
            row["support_points"] / row["stance_points"]
            if row["stance_points"]
            else np.nan
        )
        for joint, ids in [("knee", [9, 10]), ("pitch", [13, 14]), ("roll", [17, 18])]:
            v = abs(dq[i, :n][:, ids])
            for scope in ["all", "up120"] if scene == "up120" else ["all"]:
                pools[arm, guard, scope, joint].append(v)
            for side, x in zip(("left", "right"), v.T):
                edges = np.flatnonzero(np.diff(np.r_[False, x > 10, False]))
                for a, b in edges.reshape(-1, 2):
                    ms = int(b - a) * 5
                    tables["overspeed"].append(
                        dict(
                            **key,
                            joint=joint,
                            side=side,
                            first_ms=(a + 1) * 5,
                            duration_ms=ms,
                            peak=x[a:b].max(),
                        )
                    )
                    durations[arm, guard, "all", joint].append(ms)
                    if scene == "up120":
                        durations[arm, guard, "up120", joint].append(ms)


def avg(rows, k):
    x = [float(r[k]) for r in rows if np.isfinite(r[k])]
    return np.mean(x) if x else np.nan


def group(r):
    return (
        r["scene"]
        if r["scene"]
        in ("up120", "down120", "narrow_stepping_stones", "concentric_gaps")
        else "flat"
    )


def compare():
    for (arm, guard, scope, joint), data in pools.items():
        v = np.vstack(data)
        ds = durations[arm, guard, scope, joint]
        tables["peaks"].append(
            dict(
                arm=arm,
                guard=guard,
                scope=scope,
                joint=joint,
                p99=percentile(v, 99),
                p999=percentile(v, 99.9),
                maximum=v.max(),
                over10_ticks=(v > 10).any(1).mean(),
                events=len(ds),
                duration_p50_ms=percentile(ds),
                duration_p95_ms=percentile(ds, 95),
                duration_p99_ms=percentile(ds, 99),
                duration_max_ms=max(ds, default=0),
            )
        )
    groups = defaultdict(list)
    for row in tables["episodes"]:
        groups[row["arm"], row["guard"], group(row)].append(row)
    for (arm, guard, scene), rows in groups.items():
        hit = [r for r in rows if np.isfinite(r["first_height_mm"])]
        crossings = [
            r[k]
            for r in rows
            for k in ("clearance_l_mm", "clearance_r_mm")
            if np.isfinite(r[k])
        ]
        stance = sum(r["stance_points"] for r in rows)
        straight = [r for r in rows if r["scene"].startswith("straight")]
        tables["comparison"].append(
            dict(
                arm=arm,
                guard=guard,
                scene=scene,
                n=len(rows),
                completion=avg(rows, "success"),
                safe=avg(rows, "safe_guard"),
                fall=avg(rows, "fall"),
                hit_rate=len(hit) / len(rows) if scene == "up120" else np.nan,
                hit_mm=percentile([r["first_height_mm"] for r in hit]),
                impulse_Ns=avg(hit, "impulse_Ns")
                if hit
                else (0.0 if scene == "up120" and crossings else np.nan),
                approaches=sum(r["approach"] for r in rows)
                if scene == "up120"
                else np.nan,
                hit_total_ms=avg(hit, "contact_ms"),
                first_contact_ms=avg(hit, "first_contact_ms"),
                longest_p95_ms=percentile([r["longest_contact_ms"] for r in hit], 95),
                pre_hit_mm=percentile(
                    [
                        r["pre_hit_margin_mm"]
                        for r in hit
                        if np.isfinite(r["pre_hit_margin_mm"])
                    ]
                ),
                crossings=len(crossings),
                clear_mm=percentile(crossings),
                sole=sum(r["support_points"] for r in rows) / stance
                if stance
                else np.nan,
                over10=sum(r["speed_ticks"] for r in rows)
                / sum(r["ticks"] for r in rows),
                straight_abs_y_m=np.mean([abs(r["y"]) for r in straight])
                if straight
                else np.nan,
                straight_abs_yaw_deg=np.mean([abs(r["yaw_deg"]) for r in straight])
                if straight
                else np.nan,
                vx=avg(straight, "vx"),
            )
        )
    for arm in dict.fromkeys(r["arm"] for r in tables["episodes"]):
        data = [r for r in tables["comparison"] if r["arm"] == arm]
        shadow = [r for r in data if r["guard"] == "shadow"]
        strict = [r for r in data if r["guard"] == "strict"]
        up = next(r for r in shadow if r["scene"] == "up120")
        flat = next(r for r in strict if r["scene"] == "flat")
        gap = next(r for r in shadow if r["scene"] == "concentric_gaps")
        stones = next(r for r in shadow if r["scene"] == "narrow_stepping_stones")
        clean = (
            sum(
                r["success"] and not r["contact_events"]
                for r in tables["episodes"]
                if r["arm"] == arm and r["scene"] == "up120" and r["guard"] == "shadow"
            )
            / up["n"]
        )
        tables["scores"].append(
            dict(
                arm=arm,
                flat_strict=flat["safe"],
                up120=up["completion"],
                clean_up=clean,
                approaches=up["approaches"],
                up_hit=up["hit_rate"],
                impulse=up["impulse_Ns"],
                clear_mm=up["clear_mm"],
                gaps=gap["completion"],
                stones=stones["completion"],
            )
        )
        if not probe:
            complete = up["approaches"] == up["n"]
            tables["targets"].append(
                dict(
                    arm=arm,
                    flat95=bool(flat["safe"] >= 0.95),
                    hit30=bool(up["hit_rate"] <= 0.30) if complete else "接近不足",
                    impulse7=bool(up["impulse_Ns"] <= 7)
                    if complete and np.isfinite(up["impulse_Ns"])
                    else "接近不足",
                    gaps70=bool(gap["completion"] >= 0.70),
                    full94="未测",
                    occluded87="未测",
                )
            )
    expected = 3 if probe else 13
    if not preview:
        assert (
            len(tables["episodes"]) == expected * 680
            and len(tables["scores"]) == expected
        )
        assert (
            len(
                {
                    (r["arm"], r["scene"], r["guard"], r["delay_ms"], r["rep"])
                    for r in tables["episodes"]
                }
            )
            == expected * 680
        )
        assert all(
            r["n"] == (180 if r["scene"] == "flat" else 40)
            for r in tables["comparison"]
        )
    if probe:
        return [r["arm"] for r in tables["scores"]]
    chosen = []
    for arm in ("BF-R2-BC2_", "BF-R2-BC0-Stair_"):

        def rank(r):
            return (
                r["approaches"],
                r["clean_up"],
                int(r["flat_strict"] >= 0.95) + int(r["gaps"] >= 0.70),
                min(r["up120"], r["gaps"], r["stones"], r["flat_strict"]),
                r["up120"],
                -np.nan_to_num(r["impulse"], nan=1e6),
                -int(r["arm"].split("_")[-1]),
            )

        chosen.append(
            max((r for r in tables["scores"] if r["arm"].startswith(arm)), key=rank)[
                "arm"
            ]
        )
    (V / "best.txt").write_text("\n".join(chosen) + "\n")
    return list(dict.fromkeys(["BEV", *chosen, "BF-R2-BC2_600", "BF-R2-BC0-Stair_600"]))


def render(name):
    rows = tables[name]
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]

    def cell(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.5g}" if np.isfinite(x) else "—"
        return str(x)

    return "\n".join(
        lines + ["| " + " | ".join(cell(r[k]) for k in keys) + " |" for r in rows]
    )


def report():
    V.mkdir(parents=True, exist_ok=True)
    for suite in ("probe", "sparse") if preview else ("stairs", "sparse", "flat"):
        process(base / ("tmp/preview_" + suite if preview else "raw/" + suite))
    joints.write(tables)
    chosen = compare()
    (V / "models.txt").write_text("\n".join(chosen) + "\n")
    sections = [
        "# BF-R1-SW1416 速度墙单变量探针" if probe else "# BEV Full R2 上楼梯 BC 对照",
        "训练提交 `"
        + (D / ("logs/train_source.txt" if probe else "logs/commit.txt"))
        .read_text()
        .strip()
        + "`。种子 411，平地 BC 0.5。FP32 冻结配对，现场 PD、位置与力矩预算开启，速率限制和旧包络关闭。延迟为 0、5、10、15、20 ms。每个平地场景每档 4 次，复杂地形每档 8 次，分别记录影子和严格保护。所有比例均为 0–1。",
        (
            "R1 两个第 100 轮模型仅改变速度软墙起罚点，双膝 14，其余 16 rad/s。第二折点同步平移，间隔 1.5，系数保持 −0.025。单种子短探针只能衡量本次早期影响。"
            if probe
            else "仅 "
            + json.loads((D / "BF-R2-BC2/config.json").read_text())["geometry"][
                "terrain"
            ]
            + " 的 BC 取 2 或 0，其他复杂地形固定为 2。组内依次优先接近首阶次数、无撞到达率、平地与同心沟达标项数、四项通过率最低值、上楼到达率、更小冲量、较早轮次。入选 "
            + "、".join(chosen[1:3])
            + "。选优和专项使用同一批回合。"
        ),
        "## 平地严格无触发与复杂地形影子结果",
        render("scores"),
        "## 五类任务",
        "completion 为跑满或到达，safe 额外要求全程无保护触发。首阶碰撞率以全部上楼回合为分母。撞击高度取各回合首次接触中位数，冲量为命中回合首阶法向力水平分量绝对值按 5 ms 累积后的均值。脚尖球心过立面时插值并扣半径，每脚只取首次前向跨越，未跨越不计净空。该值可能来自撞后。pre_hit_mm 为首次撞击脚在碰撞前一子步的底部相对上沿高度中位数。接近指球心到立面不足 5 cm 或命中。连续接触按左右脚并集计算，列出命中回合平均总时长、首次持续时长及最长连续接触时长的 P95。sole 为支撑脚四角与地面垂直距离在 5 cm 内的点次比例，按 200 Hz 射线采样。平地直行偏移与偏航取绝对值均值。",
        render("comparison"),
        "## 200 Hz 膝踝速度",
        "速度单位 rad/s。P99 与最大值合并左右轴全部有效子步，超速率按任一侧超过 10 统计，事件按单关节连续超限计时，终止处截断。joint_speed.csv 列出 29 轴与任一轴的 10/14/16/20 四档统计，含撞前 200 ms、从首撞开始 400 ms 的六轴窗口。窗口在终止处截断，无命中不计入。",
        render("peaks"),
    ]
    if "--final" in sys.argv:
        for model in chosen:
            if model != "BEV":
                checks = json.loads((V / model / "onnx_cpu/checks.json").read_text())
                for k in ("actor", "bev_sru"):
                    x = checks[k]
                    tables["export_checks"].append(
                        dict(
                            model=model,
                            module=k,
                            frames=x["sensor_frames"],
                            max_error=x["sensor_max"],
                            mirror=x.get("sensor_mirror_max", "—"),
                        )
                    )
            for oc in (0, 50):
                raw = json.loads((V / model / f"course_{oc}.json").read_text())
                assert (
                    raw["occlusion_percent"] == oc
                    and raw["seed"] == 611
                    and raw["strategy"] == model
                )
                stats = raw["statistics"]
                assert len(stats) == 14 and all(
                    x["total"] == 256 for x in stats.values()
                )
                for name, x in stats.items():
                    tables["courses"].append(
                        dict(model=model, occlusion=oc, terrain=name, **x)
                    )
                rate = sum(x["success"] for x in stats.values()) / (14 * 256)
                threshold = "full94" if oc == 0 else "occluded87"
                next(r for r in tables["targets"] if r["arm"] == model)[threshold] = (
                    rate >= (0.94 if oc == 0 else 0.87)
                )
                base_rate = next(
                    (r["success"] for r in tables["full14"] if r["occlusion"] == oc),
                    rate,
                )
                tables["full14"].append(
                    dict(
                        model=model,
                        occlusion=oc,
                        success=rate,
                        delta_pp=100 * (rate - base_rate),
                    )
                )
        sections.extend(
            [
                "## 原协议 14 类复测",
                "独立于 B 链专项，每类 256 回合，0% 和 50% 遮挡。",
                render("full14"),
                "## CPU 导出传感器回放",
                render("export_checks"),
            ]
        )
    if not probe:
        sections[3:3] = [
            "## 分项达标情况",
            "依次为平地严格通过 ≥95%、首阶撞击 ≤30%、命中冲量 ≤7 N·s、同心沟 ≥70%、14 类无遮挡 ≥94%、50% 遮挡 ≥87%。未接近的回合不能用来证明避撞效果。",
            render("targets"),
        ]
    else:
        a, b = tables["scores"][1:]
        assert (a["arm"], b["arm"]) == ("BF-B-BC2_100", "BF-R1-SW1416")
        sections.insert(
            4,
            "相对 R1 第 100 轮，放宽阈值后本次的首阶撞击率变化为 {:+.1f} 个百分点，冲量 {:+.2f} N·s，跨越净空 {:+.1f} mm，同心沟 {:+.1f} 个百分点，窄跳石 {:+.1f} 个百分点，平地严格通过 {:+.1f} 个百分点。".format(
                *[
                    (b[k] - a[k]) * factor
                    for k, factor in [
                        ("up_hit", 100),
                        ("impulse", 1),
                        ("clear_mm", 1),
                        ("gaps", 100),
                        ("stones", 100),
                        ("flat_strict", 100),
                    ]
                ]
            ),
        )
    for name, rows in tables.items():
        if rows:
            write(V / (name + ".csv"), rows)
    (
        V / ("report.md" if probe or "--final" in sys.argv else "selection.md")
    ).write_text("\n\n".join(sections) + "\n")
    print("Selected", chosen, flush=True)


if __name__ == "__main__":
    report()
