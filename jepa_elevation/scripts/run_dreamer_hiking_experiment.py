"""Run Dreamer and IIT sequentially and compare identical cold-start test masks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.ready, args.output = args.ready.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    state = dict(status="running", pid=os.getpid(), device=args.device, started_unix=time.time())
    try:
        for stage, script, extra in (
            ("dreamer", "train_dreamer_hiking.py", ["--sequence_length", "16"]),
            ("iit_reference", "train_hiking_models.py", ["--models", "iit"]),
        ):
            command = [sys.executable, "-u", str(ROOT / "scripts" / script), "--ready", str(args.ready),
                       "--output", str(args.output / stage), "--device", args.device,
                       "--epochs", "20", "--batch_size", "16", "--seed", "7", *extra]
            with (args.output / f"{stage}.log").open("x") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                state.update(stage=stage, child_pid=process.pid, command=command)
                save(args.output / "pipeline_status.json", state)
                print(f"Started {stage}, pid={process.pid}", flush=True)
                code = process.wait()
            if code:
                raise RuntimeError(f"{stage} exited {code}; see {stage}.log")
        dreamer = json.loads((args.output / "dreamer/results.json").read_text())
        iit = json.loads((args.output / "iit_reference/results.json").read_text())["models"]["iit"]
        dc = json.loads((args.output / "dreamer/config.json").read_text())
        ic = json.loads((args.output / "iit_reference/config.json").read_text())
        assert dc["ready_manifest_sha256"] == ic["ready_manifest_sha256"]
        rows = []
        comparison = dict(manifest_sha256=dc["ready_manifest_sha256"], regions={})
        for region, d in dreamer["test"].items():
            i = iit["test"][region]
            assert d["cells"] == i["cells"]
            comparison["regions"][region] = dict(dreamer=d, iit=i)
            fmt = lambda value: f"{100 * value:.3f}" if value is not None else "N/A"
            rows.append(f"| {region} | {fmt(d['mae_m'])} | {fmt(i['mae_m'])} | {d['cells']} |")
        save(args.output / "comparison.json", comparison)
        report = "# DreamerV3 offline world model vs IIT\n\n"
        report += "Same fresh dataset, eight input frames, state history and test masks at cold-start inference. "
        report += "Both use 20 epochs and seed 7; training objectives, temporal supervision and compute differ.\n\n"
        report += "| Region | Dreamer MAE (cm) | IIT MAE (cm) | Cells |\n|---|---:|---:|---:|\n" + "\n".join(rows)
        report += "\n\nWarm sequence results are separate in dreamer/results.json and have longer context. "
        report += "One training seed; no actor/critic or online RL. Collected trajectories contain no termination examples.\n"
        (args.output / "comparison.md").write_text(report)
        state.update(status="complete", stage="comparison", finished_unix=time.time())
    except BaseException as error:
        state.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save(args.output / "pipeline_status.json", state)


if __name__ == "__main__":
    main()
