"""Paired offline comparison of velocity sources. No hardware interfaces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from .rig_sim import _run_job
from .rig_stress import MIX, TASKS

METHODS = {
    "raw": ("origin", 0),
    "raw_lpf": ("origin", 40),
    "com": ("com", 0),
    "com_lpf": ("com", 40),
    "gru": ("gru", 0),
}
SCENARIOS = ("stand", "walk", "turn", "restart")


def trials(profile, root):
    for task in SCENARIOS:
        for seed, opts in [(72, {})] + [(i, MIX) for i in (72, 73, 74)]:
            tag = "mix" if opts else "clean"
            for group in ("aligned", "fixture"):
                for method, (source, tau) in METHODS.items():
                    settings = {
                        k: v
                        for k, v in opts.items()
                        if source != "gru" or not k.startswith("odom")
                    }
                    case = replace(
                        TASKS[task],
                        name=f"{task}_{tag}_{seed}",
                        nominal_pd=group == "aligned",
                        velocity=source,
                        filter_tau_ms=tau,
                        capture_estimator=True,
                        **settings,
                    )
                    yield (
                        case,
                        root / f"{group}_{method}" / case.name,
                        "cpu",
                        profile if group == "aligned" else None,
                        "all" if group == "aligned" else False,
                        seed,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1 or not args.profile.is_file() or args.output.exists():
        parser.error(
            "Expected an archived profile, fresh output directory and positive worker count"
        )
    jobs = list(trials(args.profile, args.output))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (job, result) in enumerate(zip(jobs, pool.map(_run_job, jobs)), 1):
            print(i, len(jobs), job[1].parent.name, *result, flush=True)


if __name__ == "__main__":
    main()
