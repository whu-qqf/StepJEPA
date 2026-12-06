"""Continue the detached Hiking collection through preparation and training."""

import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/hiking_full_v1"
PYTHON = "/workspace/watch_your_step/.venv/bin/python"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    if (EXPERIMENT / "pipeline_config.json").exists():
        raise RuntimeError("A Hiking pipeline already exists; inspect its state instead of starting a duplicate")
    sources = [ROOT / "scripts/collect_hiking_dataset.py", ROOT / "scripts/prepare_hiking_data.py",
               ROOT / "scripts/train_hiking_models.py", ROOT / "scripts/report_hiking_experiment.py",
               ROOT / "scripts/audit_hiking_camera.py", ROOT / "jepa_elevation/hiking_models.py",
               ROOT / "jepa_elevation/hiking_data.py", ROOT / "jepa_elevation/hiking_camera.py",
               Path(__file__).resolve(), Path("/workspace/watch_your_step/scripts/collect_depth.py")]
    config = dict(created_at=now(), device="cuda:0", data=str(ROOT / "artifacts/hiking_v1"),
                  ready=str(ROOT / "artifacts/hiking_ready_v1"), train_seeds=[411, 412], val_seeds=[511], test_seeds=[611],
                  num_envs=4, steps_per_run=500, epochs=20, batch_size=16, training_seed=7,
                  models=["control", "jepa", "iit"], hiking_input_shape=[8, 1, 18, 32],
                  source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})
    write_json(EXPERIMENT / "pipeline_config.json", config)
    state = dict(pid=os.getpid(), status="running", phase="collection", started_at=now())
    logs = EXPERIMENT / "logs"
    logs.mkdir(exist_ok=False)
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")

    def save(**values):
        state.update(updated_at=now(), **values)
        write_json(EXPERIMENT / "pipeline_status.json", state)

    def run(phase, command):
        path = logs / f"{phase}.log"
        with path.open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(phase=phase, child_pid=process.pid, command=command, log=str(path))
            print(now(), phase, "pid", process.pid, flush=True)
            code = process.wait()
        if code:
            raise RuntimeError(f"{phase} failed with exit {code}; see {path}")

    try:
        reset = json.loads((ROOT / "artifacts/hiking_reset_v1/hiking_audit.json").read_text())
        if not reset["passed"] or reset["resets"] < 1:
            raise RuntimeError("Reset/history regression has not passed")
        collection = json.loads((EXPERIMENT / "collection_process.json").read_text())
        save(child_pid=collection["pid"], log=collection["log"])
        while True:
            path = ROOT / "artifacts/hiking_v1/status.json"
            if path.exists() and json.loads(path.read_text())["status"] == "complete":
                break
            try:
                os.kill(collection["pid"], 0)
                if Path(f"/proc/{collection['pid']}/stat").read_text().split()[2] == "Z":
                    raise ProcessLookupError()
            except ProcessLookupError:
                raise RuntimeError("Collector stopped before completion; inspect collection log")
            time.sleep(5)
        run("prepare", [PYTHON, str(ROOT / "scripts/prepare_hiking_data.py"), "--splits", str(ROOT / "artifacts/hiking_v1/splits.json"),
                        "--output", config["ready"]])
        command = [PYTHON, "-u", str(ROOT / "scripts/train_hiking_models.py"), "--ready", config["ready"], "--device", config["device"]]
        run("gpu_smoke", command + ["--output", str(EXPERIMENT / "gpu_smoke"), "--smoke_steps", "2"])
        run("train", command + ["--output", str(EXPERIMENT / "training"), "--epochs", "20", "--batch_size", "16", "--seed", "7"])
        save(status="complete", phase="complete", child_pid=None, finished_at=now())
    except BaseException as error:
        save(status="failed", error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
