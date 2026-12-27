"""Validate the paired protocol and export only complete four-model tables."""
import csv
import hashlib
import json
import os
from pathlib import Path

MODELS = ("E", "EV", "E0", "EV2")
SUITES = {"flat": (0, 15), "special": (0, 5, 10, 15), "full": (0, 15)}
JOINTS = [side+"_"+kind for kind in ("knee", "ankle_pitch", "ankle_roll") for side in ("left", "right")]


def read(path):
    obj = json.loads(path.read_text())
    json.dumps(obj, allow_nan=False)
    return obj


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(lines, header, rows):
    def fmt(x):
        if x is None:
            return "—"
        return f"{x:.6g}" if isinstance(x, float) else str(x)
    lines.extend(["", "| "+" | ".join(header)+" |", "|"+"---|"*len(header)])
    for row in rows:
        assert len(row) == len(header)
        lines.append("| "+" | ".join(map(fmt, row))+" |")
    lines.append("")


def build(root, weights):
    hashes = {k: digest(v) for k, v in weights.items()}
    lines = ["# E+ 第二轮配对评估", "",
             "E0 和 EV2 都从原始 E 的 Stage 2 终点热启动 300 轮，seed 411。"
             "EV 为第一轮模型。EV2 同时调整膝阈值、峰值聚合、速度权重和二阶平滑项，"
             "相对 E0 的差异代表组合效果。单次训练无法区分各项的独立贡献。"]
    table(lines, ["模型", "Stage 2 权重 SHA256"], list(hashes.items()))
    lines += ["## CPU FP32 导出误差", "",
              "回放列为 400 帧传感器记录中相同模块输入下的 TS 与 ONNX 最大绝对误差。"
              "Actor 另测原 E 的 4500 帧输入。镜像约束适用于 Actor 和 FPM。"]
    exports = []
    for m in ("E0", "EV2"):
        folder = root/m
        meta = read(folder/"sim_bundle/manifest.json")
        checks = read(folder/"onnx_cpu/checks.json")
        assert meta["student_iteration"] == 300 and meta["student_stage"] == 2
        for name, item in meta["weights"].items():
            assert digest(folder/"sim_bundle"/name) == item["sha256"]
            if name.startswith("student_"):
                assert item["sha256"] == hashes[m]
        for name, ref in [("actor", "actor_verification"), ("foothold_predictor", "foothold_verification"),
                          ("bev_sru", None)]:
            check = checks[name]
            assert check["sha256"] == digest(folder/"onnx_cpu"/(name+".onnx"))
            assert check["sensor_frames"] == 400 and check["sensor_max"] < 1e-5
            verified = meta[ref] if ref else {}
            if ref:
                assert verified["max_mirror_error"] == verified["max_python_error"] == check["ort_mirror_max"] == 0
            if name == "actor":
                assert check["replay_frames"] == 4500 and check["replay_mirror_max"] == 0 and check["replay_max"] < 1e-5
            exports.append([m, name, verified.get("max_python_error"), verified.get("max_mirror_error"),
                            check["ort_mirror_max"], check["ts_ort_max"], check["sensor_max"], check.get("replay_max")])
    table(lines, ["模型", "模块", "Python/TS", "TS 镜像", "ONNX 镜像", "随机输入", "传感器回放", "Actor 回放"], exports)
    lines += ["## 评估口径", "",
              "Isaac Lab，seed 611，无遮挡。每个物理子步任一膝踝轴超过 10 rad/s 计一次。"
              "速度峰值覆盖左右膝、左右踝 pitch、左右踝 roll，六轴明细见 CSV。"
              "平地每档 64 个环境，固定指令静止 2 秒、前进 10 秒、停止 4 秒，关闭航向纠偏。"
              "平地实速取前进段沿世界 X 轴的位移除以 10 秒，横移和偏航取终点绝对值均值，"
              "停距取发出停止指令后最大平面位移。运动学均值仅统计跑满轨迹，超速包含跌倒前及终止步。",
              "", "路线每类 4 难度各 64 回合，以距目标 0.4 m 内为通过，120 秒超时。"
              "路线实速取有效步机身前向均速。专项上限 0.50 m/s，跨沟两侧顶边相距 20 cm。"
              "14 类保留原路线 0.60 m/s 上限与原跨沟难度。窄跳石区长 4.5 m，长宽各缩小 5 cm，起止点 ±2.90 m。"]
    rows = []
    for suite, delays in SUITES.items():
        lines += ["## "+{"flat":"平地直行与启停", "special":"四类专项", "full":"14 类固定路线"}[suite]]
        display = []
        for ms in delays:
            cases = {}
            for m in MODELS:
                record = read(root/m/f"{suite}_{ms}ms.json")
                assert record["checkpoint_sha256"] == hashes[m] and record["strategy"] == m
                assert record["seed"] == 611 and record["suite"] == suite and record["delay_ms"] == ms
                assert record["occlusion_percent"] == record["reset_queue_errors"] == 0
                hist = record["applied_delay_histogram"]
                assert sum(hist) == hist[ms//5] > 0
                stats = record["statistics"]
                assert len(stats) == (14 if suite == "full" else 4)
                if suite == "flat":
                    assert record["command_seconds"] == [2,10,4] and not record["heading_feedback"]
                    assert set(stats) == {"0.18","0.30","0.50","0.60"}
                else:
                    assert record["route_command"]["v_x_max_m_s"] == (.5 if suite == "special" else .6)
                    if suite == "special":
                        assert record["fixed_gap_lip_width_m"] == .2
                    stats.update(record["groups"])
                cases[m] = stats
            for m in MODELS:
                assert set(cases[m]) == set(cases["E"])
            for name in cases["E"]:
                for m in MODELS:
                    r = cases[m][name]
                    n = r["total"]
                    assert n == r["success"]+r["fall"]+r["stalled"]
                    groups = {"All (4)": 4, "All (14)": 14, "Continuous (6)": 6,
                              "Stepped (4)": 4, "Sparse (4)": 4}
                    assert n == (64 if suite == "flat" else 256 * groups.get(name, 1))
                    assert r["samples_per_joint"] > 0 and r["invalid_substeps"] == 0
                    peak = max(r[key+"_max_rad_s"] for key in JOINTS)
                    rows.append(dict(suite=suite, case=name, delay_ms=ms, model=m, sha256=hashes[m],
                                     success_fraction=r["success"]/n, fall_fraction=r["fall"]/n,
                                     six_max_rad_s=peak, **r))
                    line = [ms,name,m,n,100*r["success"]/n,100*r["fall"]/n,r["vx_m_s"],100*r["six_over10_fraction"],peak]
                    if suite == "flat":
                        line += [r["abs_lateral_m"], r["abs_yaw_deg"], r["stop_distance_m"]]
                    display.append(line)
        header = ["延迟 ms", "速度或地形", "模型", "回合", "通过 %", "跌倒 %", "实速 m/s", "超速 %", "峰值 rad/s"]
        if suite == "flat":
            header += ["横移 m", "偏航 °", "停距 m"]
        table(lines, header, display)
    with (root/"E_vs_EV_vs_E0_vs_EV2.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (root/"report.md").write_text("\n".join(lines).rstrip()+"\n")


if __name__ == "__main__":
    d = Path(os.environ["D"])
    build(d/"evaluation", {"E": Path(os.environ["CK"]), "EV": Path(os.environ["R"])/"EV/stage2_final.pt",
                           "E0": d/"E0/stage2_final.pt", "EV2": d/"EV2/stage2_final.pt"})
