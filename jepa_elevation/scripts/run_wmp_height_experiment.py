"""Run a WMP-source world model and the same network without auxiliary losses."""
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
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iit_reference", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    state = dict(status="running", pid=os.getpid(), device=args.device, started_unix=time.time())
    try:
        for objective in ("world_model", "height_only"):
            command = [sys.executable, "-u", str(ROOT / "scripts/train_wmp_height.py"),
                       "--ready", str(args.ready.resolve()), "--output", str(args.output / objective),
                       "--device", args.device, "--objective", objective, "--epochs", "20",
                       "--batch_size", "16", "--seed", "7"]
            with (args.output / f"{objective}.log").open("x") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                state.update(stage=objective, child_pid=child.pid, command=command)
                save(args.output / "pipeline_status.json", state)
                print(f"Started {objective}: pid={child.pid}", flush=True)
                code = child.wait()
            if code:
                raise RuntimeError(f"{objective} exited {code}; inspect its log")
        configs = {name: json.loads((args.output / name / "config.json").read_text()) for name in ("world_model", "height_only")}
        iit_config = json.loads((args.iit_reference / "config.json").read_text())
        assert configs["world_model"]["ready_manifest_sha256"] == configs["height_only"]["ready_manifest_sha256"] == iit_config["ready_manifest_sha256"]
        assert configs["world_model"]["source_sha256"] == configs["height_only"]["source_sha256"]
        results = {name: json.loads((args.output / name / "results.json").read_text()) for name in configs}
        results["iit_reference"] = json.loads((args.iit_reference / "results.json").read_text())["models"]["iit"]
        comparison = dict(models=results, iit_reference=str(args.iit_reference.resolve()),
                          note="WMP variants share architecture, actions, seed, optimizer and updates. IIT has the same depth/state/targets/masks, but fewer action inputs and different architecture/optimizer.")
        lines = ["# WMP-source Hiking height reconstruction", "", comparison["note"], "",
                 "| Region | World model MAE (cm) | Height only MAE (cm) | IIT reference MAE (cm) |",
                 "|---|---:|---:|---:|"]
        for region in results["world_model"]["test"]:
            metrics = [results[name]["test"][region] for name in ("world_model", "height_only", "iit_reference")]
            assert len({m["cells"] for m in metrics}) == 1
            values = [f"{100*m['mae_m']:.3f}" if m["mae_m"] is not None else "N/A" for m in metrics]
            lines.append("| " + " | ".join([region, *values]) + " |")
        save(args.output / "comparison.json", comparison)
        (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
        state.update(status="complete", stage="comparison", finished_unix=time.time())
    except BaseException as error:
        state.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save(args.output / "pipeline_status.json", state)


if __name__ == "__main__":
    main()
