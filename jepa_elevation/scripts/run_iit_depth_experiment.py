"""Run the upstream D435 collector and trainer with an audited seed split."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/sensors2heightmap-isaaclab_source"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    experiment.mkdir(parents=True, exist_ok=True)
    if (experiment / "config.json").exists():
        raise RuntimeError("Use a fresh experiment directory to avoid replacing existing data or runs")
    logs = experiment / "logs"
    logs.mkdir()
    data = ROOT / "artifacts" / experiment.name
    data.mkdir(exist_ok=False)
    config = {
        "name": experiment.name, "created_at": timestamp(), "device": args.device,
        "source_commit": "496830427454b224619d41795559043c610c036c",
        "basic_locomotion_commit": "14e62a77f1a646982cab5f168938130e1bf87ed7",
        "isaaclab_commit": "ae37b028ea415c91ea2bc32609efcd759ed2b974",
        "train_seeds": [42, 43, 44], "test_seeds": [142],
        "num_envs": 64, "steps_per_seed": 1500, "steps_per_chunk": 100,
        "sensor": "realsense_d435", "sensor_errors": "sensor", "commands": "forward",
        "task": "Locomotion-Go2-Rough-Vision", "data_root": str(data),
        "training": {"epochs": 200, "batch_size": 32, "segment_length": 32,
                     "samples_per_epoch": 4000, "max_val_samples": 400,
                     "learning_rate": 3e-4, "num_workers": 4,
                     "proprio_noise": True, "step_on_message": False,
                     "relief_weight": 3.0, "relief_threshold": 0.04},
        "validation_split": "Upstream env_ids % 5 == 4; complete environment sequences held out",
        "coverage_gate": {"minimum_non_flat_fraction": 0.10, "minimum_non_flat_frames": 1000,
                          "minimum_sampled_validation_non_flat_segments": 20},
        "scope": "Native Go2 D435 baseline; not a WYS or JEPA comparison",
    }
    config["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [SOURCE / "train/collect_sensors2heightmap.py",
                                         SOURCE / "train/terrain_reconstruction_mlp.py",
                                         Path(__file__).resolve(), ROOT / "scripts/audit_iit_depth_data.py"]}
    write_json(experiment / "config.json", config)
    state = {"pipeline_pid": os.getpid(), "started_at": timestamp(), "completed_stages": []}

    cudnn = ROOT / ".venv_iit/lib/python3.12/site-packages/nvidia/cudnn/lib"
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "UV_PROJECT_ENVIRONMENT": str(ROOT / ".venv_iit"),
           "LD_LIBRARY_PATH": str(cudnn) + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
           "LD_PRELOAD": str(cudnn / "libcudnn.so.9") + (":" + os.environ["LD_PRELOAD"] if os.environ.get("LD_PRELOAD") else "")}
    uv = ["uv", "run", "--project", str(ROOT / "external/IsaacLab_iit_author"), "--no-sync", "python"]
    policy = SOURCE / "example_policy/go2/concurrent_se_vision/exported/policy.pt"

    def run(stage, command):
        log_path = logs / f"{stage}.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            state.update(status="running", stage=stage, child_pid=process.pid, stage_started_at=timestamp(),
                         log=str(log_path), command=command, updated_at=timestamp())
            write_json(experiment / "status.json", state)
            print(f"{timestamp()} {stage}: pid={process.pid}, log={log_path}", flush=True)
            code = process.wait()
        if code:
            raise RuntimeError(f"{stage} exited with code {code}; see {log_path}")
        state["completed_stages"].append(stage)
        state["updated_at"] = timestamp()
        write_json(experiment / "status.json", state)

    try:
        directories = {"train": [], "test": []}
        for split in ("train", "test"):
            for seed in config[f"{split}_seeds"]:
                directory = data / f"{split}_seed{seed}"
                directories[split].append(str(directory))
                run(f"collect_{split}_seed{seed}", uv + [str(SOURCE / "train/collect_sensors2heightmap.py"),
                    "--task", config["task"], "--sensor", config["sensor"], "--robot", "go2",
                    "--checkpoint", str(policy), "--sensor_errors", "sensor", "--forward_commands",
                    "--num_envs", str(config["num_envs"]), "--num_steps", str(config["steps_per_seed"]),
                    "--steps_per_chunk", str(config["steps_per_chunk"]), "--dataset_path", str(directory),
                    "--seed", str(seed), "--device", args.device, "--visualizer", "none"])
        write_json(experiment / "data_splits.json", directories)
        run("audit_data", uv + [str(ROOT / "scripts/audit_iit_depth_data.py"), "--experiment", str(experiment)])
        training = config["training"]
        command = uv + [str(SOURCE / "train/terrain_reconstruction_mlp.py"),
            "--dataset_path", *directories["train"], "--test_dataset_path", *directories["test"],
            "--model_path", str(experiment / "terrain_reconstructor.pt"), "--no-step_on_message",
            "--proprio_noise", "--device", args.device]
        for key in ("epochs", "batch_size", "segment_length", "samples_per_epoch", "max_val_samples",
                    "learning_rate", "num_workers", "relief_weight", "relief_threshold"):
            command += [f"--{key}", str(training[key])]
        run("train", command)
        run("summarize", uv + [str(ROOT / "scripts/summarize_iit_depth_experiment.py"), "--experiment", str(experiment)])
        state.update(status="complete", stage="complete", child_pid=None, finished_at=timestamp(), updated_at=timestamp())
        write_json(experiment / "status.json", state)
    except BaseException as error:
        state.update(status="failed", error=str(error), updated_at=timestamp())
        write_json(experiment / "status.json", state)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
