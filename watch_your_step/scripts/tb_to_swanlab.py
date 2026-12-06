"""Mirror TensorBoard event scalars into a local SwanLab run."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_VENDOR_SWANLAB = _ROOT / "vendor/swanlab_0_9_8"
if _VENDOR_SWANLAB.is_dir():
    sys.path.insert(0, str(_VENDOR_SWANLAB))

import swanlab
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--project", default="watch-your-step")
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--swanlogdir", type=Path, default=_ROOT / "logs/swanlab")
    parser.add_argument("--mode", default="local", choices=("local", "cloud", "offline"))
    parser.add_argument("--poll_interval", type=float, default=10.0)
    parser.add_argument(
        "--start_step",
        type=int,
        default=None,
        help="Only mirror events strictly after this iteration.",
    )
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    args.swanlogdir.mkdir(parents=True, exist_ok=True)
    run = swanlab.init(
        project=args.project,
        experiment_name=args.experiment_name or args.logdir.name,
        description=f"TensorBoard mirror for {args.logdir}",
        mode=args.mode,
        logdir=str(args.swanlogdir),
        config={"tensorboard_logdir": str(args.logdir)},
    )
    print(f"[SwanLab] mirroring {args.logdir} -> {args.swanlogdir}", flush=True)

    last_step: dict[str, int] = {}
    while True:
        accumulator = EventAccumulator(str(args.logdir), size_guidance={"scalars": 0})
        accumulator.Reload()
        pending: dict[int, dict[str, float]] = {}
        for tag in accumulator.Tags().get("scalars", []):
            # These tags use elapsed seconds, not the PPO iteration, as step.
            if tag.endswith("/time"):
                continue
            previous = last_step.get(tag, -1)
            for event in accumulator.Scalars(tag):
                if args.start_step is not None and event.step <= args.start_step:
                    continue
                if event.step < previous:
                    continue
                if event.step == previous and previous >= 0:
                    continue
                pending.setdefault(event.step, {})[tag] = float(event.value)
        for step in sorted(pending):
            swanlab.log(pending[step], step=step)
        for tag in accumulator.Tags().get("scalars", []):
            if tag.endswith("/time"):
                continue
            events = accumulator.Scalars(tag)
            if events:
                last_step[tag] = events[-1].step
        if pending:
            print(f"[SwanLab] synced through step {max(pending)} ({len(pending)} steps)", flush=True)
        if args.once:
            break
        time.sleep(args.poll_interval)

    run.finish()


if __name__ == "__main__":
    main()

