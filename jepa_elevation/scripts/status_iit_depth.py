"""Show collection and training progress without loading the model checkpoint."""

import argparse
import json
import os
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=Path(__file__).resolve().parents[1] / "experiments/iit_depth_native_v1")
    args = parser.parse_args()
    folder = args.experiment.resolve()
    config = json.loads((folder / "config.json").read_text())
    state = json.loads((folder / "status.json").read_text())
    try:
        os.kill(state["pipeline_pid"], 0)
        alive = True
    except ProcessLookupError:
        alive = False
    progress = {"pipeline_alive": alive, "status": state["status"], "stage": state["stage"],
                "device": config["device"], "pipeline_pid": state["pipeline_pid"],
                "stage_started_at": state["stage_started_at"], "collected": {}}
    for split in ("train", "test"):
        for seed in config[f"{split}_seeds"]:
            name = f"{split}_seed{seed}"
            # Count only chunks that the collector confirmed writing in its log.
            log = folder / "logs" / f"collect_{name}.log"
            written = re.findall(r"Saved steps (\d+)-(\d+) to:", log.read_text(errors="replace")) if log.exists() else []
            steps = sum(int(last) - int(first) + 1 for first, last in written)
            progress["collected"][name] = {"steps": steps, "frames": steps * config["num_envs"],
                                           "target_steps": config["steps_per_seed"]}
    training_log = folder / "logs/train.log"
    if training_log.exists():
        content = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", training_log.read_text(errors="replace"))
        epochs = re.findall(r"Epoch (\d+)/(\d+) \| ([^\r\n]+)", content)
        progress["last_completed_epoch"] = int(epochs[-1][0]) if epochs else 0
        progress["target_epochs"] = config["training"]["epochs"]
        if epochs:
            progress["last_epoch_metrics"] = epochs[-1][2]
        batches = re.findall(r"train:\s*\d+%[^\r\n]*", content)
        if batches:
            progress["latest_training_progress"] = batches[-1]
    if "error" in state:
        progress["error"] = state["error"]
    print(json.dumps(progress, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
