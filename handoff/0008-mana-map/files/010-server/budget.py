#!/usr/bin/env python3
"""Replay the paired timing aggregates of 009-orin (39b8021), without loading model code.

Usage: python3 -IB budget.py /path/to/files/009-orin
Only aggregate JSON is written, to stdout. All input files are read-only.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


MANIFEST = "f2a2c8607ddd8bdb15c889bb91cb7f67a43095c7af4234a6d179551b88450883"
TARGET = 120.0


def percentile(values, p):
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p / 100
    frac = idx - int(idx)
    return ordered[int(idx)] * (1 - frac) + ordered[math.ceil(idx)] * frac


def stats(values):
    return {
        "p50": round(percentile(values, 50), 4),
        "p95": round(percentile(values, 95), 4),
        "p99": round(percentile(values, 99), 4),
        "max": round(max(values), 4),
        "gt120": sum(t > TARGET for t in values),
        "gt200": sum(t > 200 for t in values),
    }


def read_checked(folder):
    manifest = (folder / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Expected the 39b8021 handoff manifest")
    for line in manifest.decode().splitlines():
        digest, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch for {name}")
    expected = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["timing"]
    with (folder / "timing.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["index"]) for r in rows] != list(range(150)):
        raise ValueError("Expected 150 consecutive decision indices starting at zero")

    columns = {}
    for row in rows:
        d = {k: float(v) for k, v in row.items() if k != "index"}
        d["sdk_to_receive"] = d["sdk_to_both"] - d["receive_to_both"]
        d["wait"] = d["receive_to_both"] - d["processing_both"]
        d["sdk_to_start_pair"] = d["sdk_to_both"] - d["pair"]
        d["pair_overhead"] = d["pair"] - d["a"] - d["b"]
        d["single_b_est"] = d["sdk_to_start_pair"] + d["b"]
        d["single_b_non_yolo_est"] = d["single_b_est"] - d["yolo"]
        total = sum(d[k] for k in ("yolo", "projection", "transfer_fk", "pair"))
        if abs(total - d["processing_both"]) > 1e-5:
            raise ValueError("Processing component sum mismatch")
        if not all(math.isfinite(t) and t >= 0 for t in d.values()):
            raise ValueError("Nonfinite or negative latency")
        for k, t in d.items():
            columns.setdefault(k, []).append(t)

    base = columns["single_b_non_yolo_est"]
    computed = {
        "n": len(rows),
        "units": "ms",
        "stages": {k: stats(v) for k, v in columns.items()},
        "estimated_single_b_if_fixed_yolo_ms": {
            str(ms): stats([x + ms for x in base]) for ms in (20, 30, 40, 50, 60)
        },
        "fixed_yolo_budget_for_120_p95_ms": round(TARGET - percentile(base, 95), 4),
        "image_decision_over_401": sum(t > 401 for t in columns["camera_decision"]),
    }
    if computed != expected:
        raise ValueError("Recomputed aggregates disagree with summary.json timing")
    return columns, computed


def scenario(base, yolo):
    # Costs are evaluated pairwise before sorting. All 150 residuals here are below 120 ms.
    if max(base) >= TARGET or min(yolo) <= 0:
        raise ValueError("No finite all-frame speedup bound or invalid YOLO latency")

    def scaled(factor):
        return [b + y / factor for b, y in zip(base, yolo)]

    # A uniform multiplier for every historical YOLO latency, including pre/post.
    # The top quantile's frame membership changes with the multiplier.
    all_factor = max(y / (TARGET - b) for b, y in zip(base, yolo))
    lo, hi = 0.0, 2 * all_factor
    for _ in range(64):
        mid = (lo + hi) / 2
        if percentile(scaled(mid), 95) <= TARGET:
            hi = mid
        else:
            lo = mid

    # Conservative rounding for the sufficient all-frame bounds.
    max_cost = math.floor((TARGET - max(base)) * 1e4) / 1e4
    min_factor = math.ceil(all_factor * 1e6) / 1e6
    if max(base) + max_cost > TARGET or max(scaled(min_factor)) > TARGET:
        raise ValueError("All-frame bound verification failed")
    return {
        "non_yolo_est": stats(base),
        "fixed_yolo_ms": {
            str(ms): stats([b + ms for b in base]) for ms in (20, 30, 35, 38, 40, 45, 50)
        },
        "whole_yolo_speedup_x": {
            str(f): stats(scaled(f)) for f in (1, 1.5, 2, 2.5, 3, 4)
        },
        "p95_120_thresholds_approx": {
            "fixed_yolo_ms": round(TARGET - percentile(base, 95), 6),
            "whole_yolo_speedup_x": round(hi, 8),
        },
        "all_150_at_most_120_sufficient_alternatives": {
            "max_yolo_ms_every_frame": max_cost,
            "min_whole_yolo_speedup_x_every_frame": min_factor,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Path to files/009-orin")
    columns, summary = read_checked(parser.parse_args().folder)
    base = columns["single_b_non_yolo_est"]
    wait = columns["wait"]
    capped = [b - max(0, w - 5) for b, w in zip(base, wait)]
    result = {
        "source": "39b8021 handoff/0008-mana-map/files/009-orin",
        "manifest_sha256": MANIFEST,
        "verified_files": 4,
        "timing_summary_matches": True,
        "n": summary["n"],
        "units": "ms",
        "method": [
            "Linear quantiles at index (n-1)*p/100. gt120 and gt200 count strict exceedances before rounding.",
            "Estimated single B = sdk_to_both - pair + b. Replace only the paired YOLO cost and indicated wait.",
            "Fixed cost and proportional speedup are alternative models. A fixed cost is not a YOLO P95 target.",
            "All-frame bounds apply only to these 150 residuals. Scheduling and selected frames are held fixed.",
            "No estimator here measures actual single-B runtime or predicts performance on new data.",
        ],
        "original_stages": summary["stages"],
        "image_decision_over_401": summary["image_decision_over_401"],
        "historical_wait": scenario(base, columns["yolo"]),
        "wait_min_original_5ms": scenario(capped, columns["yolo"]),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
