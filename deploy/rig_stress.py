"""Offline G1 perturbation sweep. No ROS, DDS or hardware profile export."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .rig_sim import CASES, Case, _run_job

# Synthetic stress values, not measurements of a particular robot.
FACTORS = {
    "depth": dict(depth_ms=40, depth_std_m=0.02),
    "odom": dict(odom_ms=40, odom_std_mps=0.04),
    "imu": dict(imu_ms=10, gyro_std_rps=0.03, attitude_std_deg=0.3),
    "reply": dict(reply_ms=8, jitter_ms=4),
    "motor": dict(motor_ms=6),
    "friction": dict(friction=0.55),
    "load": dict(load_kg=1.0),
}
MIX = {key: value for options in FACTORS.values() for key, value in options.items()}
TASKS = {
    "stand": CASES["quiet"],
    "slow": Case("slow", ((2, 0, 0), (6, 0.18, 0), (4, 0, 0))),
    "walk": Case("walk", ((2, 0, 0), (6, 0.30, 0), (4, 0, 0))),
    "release": CASES["release20"],
    "restart": CASES["restart"],
    "turn": CASES["turn"],
    "curve": CASES["curve"],
    **{
        t: Case(t, ((2, 0, 0), (16, 0.30, 0), (4, 0, 0)), terrain=t)
        for t in ["stairs", "down", "stones"]
    },
}


def idle_trials(profile, root):
    conditions = dict(
        clean={},
        **FACTORS,
        mix=MIX,
        odom_delay=dict(odom_ms=40),
        odom_noise=dict(odom_std_mps=0.04),
        mix_no_odom={k: v for k, v in MIX.items() if not k.startswith("odom")},
    )
    for tag, opts in conditions.items():
        noisy = any(
            k.endswith(("_std_m", "_std_deg", "_std_rps", "_std_mps", "jitter_ms"))
            for k in opts
        )
        for seed in (72, 73, 74) if noisy else (72,):
            case = replace(
                TASKS["stand"],
                name=f"{tag}_{seed}",
                nominal_pd=True,
                velocity="com",
                **opts,
            )
            yield case, root / "aligned" / case.name, "cpu", profile, "all", seed


def idle_metrics(folder):
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        d = z["drive"]
        keep = d["sent_ns"] >= 2_000_000_000
        if len(d) != 3000 or keep.sum() != 2000:
            return dict(
                name=folder.name,
                latch=bool(d["zero_latched"].any()),
                joint_rms=None,
                pelvis_rms=None,
                gyro_rms=None,
                drift=None,
            )
        xy = z["qpos"][keep, :2]
        return dict(
            name=folder.name,
            latch=bool(d["zero_latched"].any()),
            joint_rms=float(np.mean(d["velocity"][keep, :15] ** 2) ** 0.5),
            pelvis_rms=float(
                np.mean(np.sum(z["linear"][keep, :2] ** 2, axis=1)) ** 0.5
            ),
            gyro_rms=float(np.mean(np.sum(z["angular"][keep] ** 2, axis=1)) ** 0.5),
            drift=float(np.linalg.norm(xy[-1] - xy[0])),
        )


def trials(profile, root, *, include_slow=False):
    for group in ("draft", "aligned", "fixture"):
        source = None if group == "fixture" else profile
        rate = "all" if group == "aligned" else False
        for task, base in TASKS.items():
            if task in ("slow", "release") and not include_slow:
                continue
            conditions = [("clean", 72, {})]
            if task == "walk":
                conditions.extend((tag, 72, opts) for tag, opts in FACTORS.items())
            if group != "draft":
                conditions.extend(("mix", seed, MIX) for seed in (72, 73, 74))
            for tag, seed, opts in conditions:
                name = f"{task}_{tag}_{seed}"
                case = replace(
                    base,
                    name=name,
                    velocity="origin" if group == "draft" else "com",
                    nominal_pd=group == "aligned",
                    **opts,
                )
                yield case, root / group / name, "cpu", source, rate, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--suite",
        choices=("standard", "idle", "full"),
        default="standard",
        help="full adds historical low-speed cases",
    )
    args = parser.parse_args()
    if args.jobs < 1 or not args.profile.is_file() or args.output.exists():
        parser.error(
            "Supply a local archived profile, positive jobs and fresh output path"
        )
    jobs = list(
        idle_trials(args.profile, args.output)
        if args.suite == "idle"
        else trials(args.profile, args.output, include_slow=args.suite == "full")
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (job, result) in enumerate(zip(jobs, pool.map(_run_job, jobs)), 1):
            print(i, len(jobs), job[1].parent.name, *result, flush=True)

    if args.suite == "idle":
        rows = [idle_metrics(job[1]) for job in jobs]
        with (args.output / "idle.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
