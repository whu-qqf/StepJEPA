"""Offline analysis of read-only velocity pairs and optional G1 drive traces."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .g1 import SDK_NAMES


def stats(x):
    x = np.asarray(x, dtype=float)
    if not x.size or not np.isfinite(x).all():
        return None
    return dict(
        zip(
            ("min", "p50", "p95", "max"), map(float, np.percentile(x, [0, 50, 95, 100]))
        )
    )


def timing_summary(data):
    start, end = data["capture_window_s"]
    native = data["native_timing"]
    packets = data["odom_packets"][:, 0]
    ros = packets[(packets >= start) & (packets < end)]
    events = data["gc_events"]
    pauses = 1000 * (events[:, 2] - events[:, 1])
    result = dict(
        gc_enabled=bool(data["gc_enabled"]),
        gc_count=len(events),
        gen2_count=int(np.count_nonzero(events[:, 0] == 2)),
        gc_events_dropped=int(data["gc_events_dropped"]),
        max_gc_pause_ms=float(np.max(pauses, initial=0)),
        native_packets=len(native),
        pipe_and_decode_ms=stats(1000 * (native[:, 1] - native[:, 0])),
    )
    gaps = {}
    for name, stamps in (
        ("native", native[:, 0]),
        ("reader", native[:, 1]),
        ("sample", data["state_s"]),
        ("odom", ros),
    ):
        if len(stamps) < 2:
            continue
        i = int(np.argmax(np.diff(stamps)))
        a, b = stamps[i : i + 2]
        overlap = np.maximum(
            0, np.minimum(events[:, 2], b) - np.maximum(events[:, 1], a)
        )
        gaps[name] = dict(
            start_s=float(a - start),
            end_s=float(b - start),
            duration_ms=float(1000 * (b - a)),
            gc_overlap_ms=float(1000 * overlap.sum()),
        )
        if name == "native":
            gaps[name]["tick_delta"] = (
                int(native[i + 1, 2]) - int(native[i, 2])
            ) % 2**32
    result["longest_intervals"] = gaps
    return result


def velocity_summary(data):
    t = data["state_s"]
    result = dict(samples=len(t), period_ms=stats(1000 * np.diff(t)))
    intervals = np.diff(t)
    result["invalid_intervals"] = int(
        np.count_nonzero((intervals < 0.010) | (intervals > 0.035))
    )
    if "native_timing" in data:
        result["timing"] = timing_summary(data)
    for key in ("topic", "child_frame", "model_sha256", "offset_to_com_m"):
        if key in data:
            result[key] = np.asarray(data[key]).tolist()
    if "odom_packets" in data:
        packets = data["odom_packets"]
        header = packets[:, 1]
        result.update(
            odom_packets=len(packets),
            repeated_headers=int(sum(np.diff(header) == 0)),
            reversed_headers=int(sum(np.diff(header) < 0)),
            invalid_headers=int(sum(~(header > 0))),
        )
        if packets.shape[1] == 9 and np.all(header > 0):
            offset = 1000 * (packets[:, 5] - header)
            result["callback_minus_header_ms_if_synchronized"] = stats(offset)
            result["callback_minus_header_deviation_ms"] = stats(
                offset - np.median(offset)
            )
            result["ros_minus_monotonic_step_ms"] = stats(
                1000 * np.diff(packets[:, 5] - packets[:, 0])
            )
    if "pairing_error" in data:
        return dict(**result, pairing_error=str(data["pairing_error"]))
    use = t >= t[0] + 1
    age = t - data["odom_s"]
    result["callback_to_state_ms"] = stats(1000 * age)
    if "odom_ros_s" in data and np.all(data["odom_header_s"] > 0):
        combined = age + (data["odom_ros_s"] - data["odom_header_s"])
        result["header_to_state_ms_if_synchronized"] = stats(1000 * combined)
        result["outside_header_0_to_60ms"] = int(
            np.sum((combined < 0) | (combined > 0.060))
        )
    for name in ("gru_com", "odom", "odom_com"):
        if name in data:
            v = data[name][use]
            result[name] = dict(
                mean_xyz_mps=v.mean(axis=0).tolist(),
                speed_mps=stats(np.linalg.norm(v, axis=1)),
            )
    if "odom_com" in data:
        diff = data["gru_com"][use] - data["odom_com"][use]
        result["gru_minus_odom_com"] = dict(
            bias_mps=diff.mean(axis=0).tolist(),
            rms_mps=np.sqrt(np.mean(diff**2, axis=0)).tolist(),
            norm_mps=stats(np.linalg.norm(diff, axis=1)),
        )
    return result


def trace_summary(z, profile=None, pairs=None):
    d = z["drive"]
    if (
        not len(d)
        or tuple(z["sdk_names"]) != SDK_NAMES
        or np.any(np.diff(d["sent_ns"]) <= 0)
    ):
        raise ValueError("Need chronological 29-joint SDK PR trace")
    t = (d["sent_ns"] - d["sent_ns"][0]) * 1e-9
    locked = np.flatnonzero(d["zero_latched"])
    k = int(locked[0]) if len(locked) else None
    result = dict(writes=len(d), first_latch_s=None if k is None else float(t[k]))
    samples = None
    if pairs is not None:
        if "config" in z or "pairing_error" in pairs:
            raise ValueError(
                "Cannot join a simulation or unpaired sensors to field data"
            )
        # Both processes must refer to the same LowState packet. Ignore HELD ticks
        # that occur on multiple writes. Never estimate a clock shift from velocity.
        _, ids, idx = np.intersect1d(
            d["feedback_tick"], pairs["tick"], return_indices=True
        )
        delta = d["feedback_ns"][ids] * 1e-9 - pairs["state_s"][idx]
        valid = np.abs(delta) <= 0.010
        if valid.sum() < 10:
            raise ValueError(
                "Insufficient matching LowState ticks within 10 ms on this host"
            )
        result["matching_ticks"] = int(valid.sum())
        result["reader_skew_ms"] = stats(delta[valid] * 1000)
        samples = (ids[valid], idx[valid])
    limits = None
    if profile is not None:
        limits = np.array(
            [profile["joints"][name]["speed"] for name in SDK_NAMES], dtype=np.float32
        )
        if not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError("Invalid profile joint speed limits")
        over = np.abs(d["velocity"]) > limits
        first = np.flatnonzero(over.any(axis=1))
        result["first_speed_excess_s"] = float(t[first[0]]) if len(first) else None
        result["first_speed_excess_slots"] = (
            np.flatnonzero(over[first[0]]).tolist() if len(first) else []
        )
    if k is None:
        return result, []
    result["latched_at_first_record"] = k == 0
    result["latch_phase"] = int(d["phase"][k])
    result["latch_speed_excess_slots"] = (
        np.flatnonzero(over[k]).tolist() if limits is not None else None
    )
    if samples is not None:
        ids, idx = samples
        before = np.flatnonzero(ids <= k)
        if len(before):
            j = before[np.argmax(ids[before])]
            result["last_paired_tick_before_latch_ms"] = float(
                1000 * (t[k] - t[ids[j]])
            )
            if (
                t[k] - t[ids[j]] <= 0.060
                and pairs["state_s"][idx[j]] - pairs["state_s"][0] >= 1
            ):
                result["near_latch_mps"] = {
                    key: pairs[key][idx[j]].tolist()
                    for key in ("gru_com", "odom", "odom_com")
                    if key in pairs
                }
    slots = sorted(
        {3, 4, 5, 9, 10, 11, 13, *(result["latch_speed_excess_slots"] or [])}
    )
    rows = []
    before = (t >= t[k] - 0.25) & (t < t[k])
    result["joints"] = {}
    for slot in slots:
        entry = dict(
            dq_rad_s=float(d["velocity"][k, slot]),
            pre_abs_dq_rad_s=stats(abs(d["velocity"][before, slot])),
        )
        if limits is not None:
            entry["limit_rad_s"] = float(limits[slot])
        if before.any():
            for field, other in (
                ("requested", "before_rate"),
                ("before_rate", "before_effort"),
                ("before_effort", "target"),
                ("target", "position"),
            ):
                entry[f"pre_abs_{field}_minus_{other}_rad"] = stats(
                    abs(d[field][before, slot] - d[other][before, slot])
                )
        result["joints"][SDK_NAMES[slot]] = entry
    replies = {int(r["seq"]): r for r in z["policy"]} if "policy" in z else {}
    for i in np.flatnonzero(abs(t - t[k]) <= 0.250001):
        for slot in slots:
            row = dict(
                relative_ms=round(float((t[i] - t[k]) * 1000), 4),
                tick=int(d["feedback_tick"][i]),
                seq=int(d["reply_seq"][i]),
                locked=int(d["zero_latched"][i]),
                slot=slot,
                joint=SDK_NAMES[slot],
            )
            row.update(
                {
                    name: float(d[name][i, slot])
                    for name in (
                        "requested",
                        "before_rate",
                        "before_effort",
                        "target",
                        "position",
                        "velocity",
                        "tau_est",
                    )
                }
            )
            r = replies.get(row["seq"])
            for name in ("raw", "clipped", "linear", "command"):
                value = (
                    None
                    if r is None
                    else r[name][slot if name in ("raw", "clipped") else 0]
                )
                row[
                    "policy_" + name + ("_x" if name in ("linear", "command") else "")
                ] = float(value) if value is not None and np.isfinite(value) else None
            rows.append(row)
    return result, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "trace", "profile", "output"):
        p.add_argument("--" + name, type=Path, required=name == "output")
    a = p.parse_args()
    if not (a.pairs or a.trace) or (a.profile and not a.trace):
        p.error("Provide --pairs or --trace. A profile needs a trace.")
    out = {}
    pairs = None
    rows = []
    if a.pairs:
        with np.load(a.pairs, allow_pickle=False) as z:
            pairs = dict(z)
        out["velocity"] = velocity_summary(pairs)
    if a.trace:
        profile = json.loads(a.profile.read_text()) if a.profile else None
        with np.load(a.trace, allow_pickle=False) as z:
            if a.profile and "config" in z:
                config = json.loads(str(z["config"]))
                if (
                    config["profile_hash"]
                    != hashlib.sha256(a.profile.read_bytes()).hexdigest()
                ):
                    raise ValueError("Profile does not match this simulation")
            out["drive"], rows = trace_summary(z, profile, pairs)
            if a.profile:
                out["drive"]["profile_sha256"] = hashlib.sha256(
                    a.profile.read_bytes()
                ).hexdigest()
    serialized = json.dumps(out, indent=2, allow_nan=False)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "report.json").write_text(serialized + "\n")
    if rows:
        with (a.output / "first_latch.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(a.output / "report.json")


if __name__ == "__main__":
    main()
