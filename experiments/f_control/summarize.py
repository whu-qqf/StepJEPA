"""Post-process only valid substeps. No resampling or per-episode percentile averaging."""

from pathlib import Path
from collections import defaultdict
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "evaluation"
SIX = [9, 10, 13, 14, 17, 18]
KEY = ["scene", "arm", "delay_ms", "guard"]
FLAGS = "pd_fault position speed torque tilt gyro hard latched blocked drop fall goal".split()


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(float(v), 8)
                    if isinstance(v, (np.floating, float)) and np.isfinite(v)
                    else ""
                    if isinstance(v, (np.floating, float))
                    else v
                    for k, v in row.items()
                }
            )


def first(mask):
    return int(mask.argmax()) if mask.any() else None


def clearance(d, side):
    x, z = d["toe_x_" + side], d["clear_" + side]
    i = first((x[1:] >= 0) & (x[:-1] < 0))
    if i is None:
        return np.nan
    return 1000 * (z[i] - x[i] * (z[i + 1] - z[i]) / (x[i + 1] - x[i]))


def summarize(folder, tables):
    meta = json.loads((folder / "meta.json").read_text())
    names = meta["names"]
    assert not meta["reset_errors"] and meta["target_max_error"] < 1e-6
    assert [names[i] for i in SIX] == [
        s + "_" + j + "_joint"
        for j in ("knee", "ankle_pitch", "ankle_roll")
        for s in ("left", "right")
    ]
    trace, dq, rate = [
        np.load(folder / (k + ".npy"), mmap_mode="r") for k in ("trace", "dq", "rate")
    ]
    groups = defaultdict(list)
    for i, (scene, arm, delay, strict, rep) in enumerate(meta["rows"]):
        groups[
            scene,
            meta["labels"][i * len(meta["labels"]) // len(meta["rows"])]
            if meta.get("labels")
            else "ABCDE"[arm],
            delay * 5 if delay >= 0 else "orin",
            ("shadow", "strict")[strict],
        ].append(i)
    for group, ids in groups.items():
        key = dict(zip(KEY, group))
        scene = group[0]
        up = scene.startswith("up")
        stairs = up or scene.startswith("down")
        flat = scene.startswith(("stand", "straight", "stop"))
        episodes, speeds, clips, phases = [], [], [], defaultdict(list)
        for i in ids:
            data = dict(zip(meta["channels"], trace[i].T))
            n = int(data["valid"].sum())
            assert n > 0 and data["valid"][:n].all()
            d = {k: v[:n] for k, v in data.items()}
            v = abs(dq[i, :n])
            rates = rate[i, :n]
            speeds.append(v)
            clips.append(rates)
            fast = (v > 10).any(axis=1)
            six = (v[:, SIX] > 10).any(axis=1)
            assert np.array_equal(fast, d["speed"])
            over = first(fast)
            axis = first(v[over] > 10) if over is not None else None
            knee = first((v[:, 9:11] > 10).any(axis=1))
            kj = first(v[knee, 9:11] > 10) + 9 if knee is not None else None
            contact = first((d["hit_l"] > -0.5) | (d["hit_r"] > -0.5)) if up else None
            events = {k: int(d[k].any()) for k in FLAGS}
            if group[-1] == "strict" and events["latched"]:
                # Command observed in the sampling hook precedes the next observation.
                t = first(d["latched"])
                assert not d["command"][(t // 4 + 1) * 4 :].any()
            if group[-1] == "shadow":
                assert not events["latched"]
            if group[2] != "orin":
                assert (d["delay"] == group[2]).all()
            else:
                for ms, count in zip(*np.unique(d["delay"][::4], return_counts=True)):
                    tables["orin"].append(
                        dict(
                            **key,
                            rep=meta["rows"][i][-1],
                            effective_ms=int(ms),
                            requests=count,
                        )
                    )
            for event in (
                "speed",
                "position",
                "torque",
                "pd_fault",
                "tilt",
                "gyro",
                "drop",
                "latched",
                "blocked",
            ):
                mask = d[event].astype(bool)
                if not mask.any():
                    continue
                edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                for a, b in edges.reshape(-1, 2):
                    tables["events"].append(
                        dict(
                            **key,
                            rep=meta["rows"][i][-1],
                            event=event,
                            first_ms=(a + 1) * 5,
                            last_ms=b * 5,
                            duration_ms=(b - a) * 5,
                            first_joint=names[first(v[a] > 10)]
                            if event == "speed"
                            else "",
                        )
                    )
            guard = (d["position"] + d["torque"] + d["speed"] + d["hard"]) > 0
            trip = first(guard)
            cause = (
                ""
                if trip is None
                else "+".join(k for k in FLAGS[:6] if d[k][trip]) or "hard"
            )
            limit = 2400 if scene.startswith("straight") else 3200
            success = (n == limit if flat else events["goal"]) and not events["fall"]
            success = int(success and not (group[-1] == "strict" and events["hard"]))
            idx = np.arange(n)
            if scene == "stand":
                phase = np.full(n, "stand")
            elif stairs:
                edge = int(scene[-3:]) / 100
                phase = np.select(
                    [idx < 400, d["x"] < edge - 0.30, d["x"] < edge + 1.44],
                    ["stand", "approach", "stairs"],
                    default="exit",
                )
            else:
                phase = np.select(
                    [idx < 400, idx < 600, idx >= 2400 if flat else False],
                    ["stand", "start", "stop"],
                    default="travel",
                )
            for label in np.unique(phase):
                mask = phase == label
                phases[label].append(
                    [
                        mask.sum(),
                        fast[mask].sum(),
                        six[mask].sum(),
                        guard[mask].sum(),
                        rates[mask, 9:11].sum(),
                    ]
                )
            idx_end = min(2399 if flat else n - 1, n - 1)
            walk = (
                (d["x"][idx_end] - d["x"][399]) / ((idx_end - 399) * 0.005)
                if idx_end > 399
                else np.nan
            )
            stop = scene.startswith("stop") and n >= 2800
            height = (
                max(d["hit_l"][contact], d["hit_r"][contact])
                if contact is not None
                else np.nan
            )

            def ms(j):
                return (j + 1) * 5 if j is not None else np.nan

            row = dict(
                **key,
                rep=meta["rows"][i][-1],
                ticks=n,
                success=success,
                safe_speed=success * int(not fast.any()),
                safe_guard=success * int(not guard.any()),
                protect=int(guard.any()),
                first_guard_ms=ms(trip),
                first_guard=cause,
                speed_ticks=int(fast.sum()),
                six_ticks=int(six.sum()),
                first_speed_ms=ms(over),
                first_joint=names[axis] if axis is not None else "",
                first_rate_50ms=rates[over - 10 : over, axis].mean()
                if over is not None and over >= 10
                else np.nan,
                peak_rad_s=v.max(),
                six_peak=v[:, SIX].max(),
                peak_tau=d["peak_tau"].max(),
                first_riser_ms=ms(contact),
                first_height_mm=1000 * height,
                speed_minus_hit_ms=ms(over) - ms(contact),
                riser_ticks=int(((d["hit_l"] > -0.5) | (d["hit_r"] > -0.5)).sum())
                if up
                else 0,
                any_face_ticks=int(((d["face_l"] >= 0) | (d["face_r"] >= 0)).sum())
                if up
                else 0,
                clearance_l_mm=clearance(d, "l") if up else np.nan,
                clearance_r_mm=clearance(d, "r") if up else np.nan,
                vx=walk,
                x=d["x"][-1],
                y=d["y"][-1],
                yaw_deg=np.rad2deg(d["yaw"][-1]),
                stop_dx=d["x"][-1] - d["x"][2399] if stop else np.nan,
                stop_abs_v2=abs(d["vx"][2799]) if stop else np.nan,
                mae_cm=100 * d["height_mae"][4:].mean() if n > 4 else np.nan,
                clipped_mae_cm=100 * d["height_mae_clip"][4:].mean()
                if n > 4
                else np.nan,
                **{
                    k: d[k].mean()
                    for k in ("delay", "age_ms", "pos_clip", "rate_clip", "effort_clip")
                },
                **events,
            )
            row.update(
                first_knee_ms=ms(knee),
                knee_minus_hit_ms=ms(knee) - ms(contact),
                knee_rate_50ms=rates[knee - 10 : knee, kj].mean()
                if knee is not None and knee >= 10
                else np.nan,
                first_knee=names[kj] if kj is not None else "",
                x_first_speed=d["x"][over] if over is not None else np.nan,
                x_first_guard=d["x"][trip] if trip is not None else np.nan,
                beyond_stairs=int(d["x"].max() >= edge + 1.52) if stairs else np.nan,
                passed_x=int(d["x"].max() >= 3.1) if stairs else np.nan,
                early_speed=int(fast[400:600].any()),
                approach_speed=int(fast[phase == "approach"].any()),
                stair_speed=int(fast[phase == "stairs"].any()),
            )
            if meta.get("labels"):
                row.update(
                    start_ankle=int((v[400:600, SIX[2:]] > 10).any()),
                    knee_after_hit=int(
                        contact is not None and (v[contact + 1 :, 9:11] > 10).any()
                    ),
                    torso_stop_rms=float(
                        np.sqrt(np.mean(d["torso_gyro_xy"][2400:] ** 2))
                    )
                    if stop
                    else np.nan,
                    **{names[j] + "_peak": v[:, j].max() for j in SIX},
                )
            if up:
                for side in ("l", "r"):
                    face = d["face_" + side]
                    for j in range(4):
                        edges = np.flatnonzero(np.diff(np.r_[False, face == j, False]))
                        for a, b in edges.reshape(-1, 2):
                            tables["contacts"].append(
                                dict(
                                    **key,
                                    rep=row["rep"],
                                    side=side,
                                    riser=j + 1,
                                    first_ms=ms(a),
                                    duration_ms=(b - a) * 5,
                                    first_height_mm=d["hit_" + side][a] * 1000
                                    if j == 0
                                    else np.nan,
                                    relative_to_first_speed_ms=ms(a) - ms(over),
                                )
                            )
            episodes.append(row)
            tables["episodes"].append(row)
        vals = np.vstack(speeds)
        masks = np.vstack(clips)
        percentiles = np.quantile(vals, [0.95, 0.99, 1], axis=0)
        for j, name in enumerate(names):
            tables["joints"].append(
                dict(
                    **key,
                    joint=name,
                    ticks=len(vals),
                    p95=percentiles[0, j],
                    p99=percentiles[1, j],
                    maximum=percentiles[2, j],
                    over10=(vals[:, j] > 10).mean(),
                    rate_hit=masks[:, j].mean(),
                )
            )
        for label, parts in phases.items():
            ticks, fast, six, protected, knee = np.sum(parts, axis=0)
            tables["phases"].append(
                dict(
                    **key,
                    phase=label,
                    ticks=ticks,
                    over10=fast / ticks,
                    six_over10=six / ticks,
                    protected=protected / ticks,
                    knee_slew=knee / (ticks * 2),
                )
            )

        def series(k, episodes=episodes):
            return np.array([e[k] for e in episodes], dtype=float)

        def avg(k):
            x = series(k)
            return np.nanmean(x) if np.isfinite(x).any() else np.nan

        def median(k):
            x = series(k)
            return np.nanmedian(x) if np.isfinite(x).any() else np.nan

        tables["summary"].append(
            dict(
                **key,
                n=len(ids),
                ticks=len(vals),
                over10=series("speed_ticks").sum() / len(vals),
                six_over10=series("six_ticks").sum() / len(vals),
                hit_count=np.isfinite(series("first_riser_ms")).sum(),
                impact_mm_median=median("first_height_mm"),
                lag_ms_median=median("speed_minus_hit_ms"),
                hit_before_speed=(series("speed_minus_hit_ms") > 0).sum(),
                **{
                    k: avg(k)
                    for k in [
                        "success",
                        "safe_speed",
                        "safe_guard",
                        "protect",
                        "first_speed_ms",
                        "first_rate_50ms",
                        "vx",
                        "y",
                        "yaw_deg",
                        "stop_dx",
                        "stop_abs_v2",
                        "mae_cm",
                        "clipped_mae_cm",
                        "delay",
                        "age_ms",
                        "pos_clip",
                        "rate_clip",
                        "effort_clip",
                        "clearance_l_mm",
                        "clearance_r_mm",
                        *FLAGS,
                    ]
                },
            )
        )


if __name__ == "__main__":
    tables = defaultdict(list)
    for name in sys.argv[1:] or ("flat", "stairs", "sparse"):
        summarize(ROOT / "raw" / name, tables)
        print("processed", name, flush=True)
    for name, rows in tables.items():
        write(OUT / (name + ".csv"), rows)
