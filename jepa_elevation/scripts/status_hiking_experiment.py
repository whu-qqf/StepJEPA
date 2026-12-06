"""Read the detached Hiking experiment's current collection/training state."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/hiking_full_v1"


def main():
    state = json.loads((EXPERIMENT / "pipeline_status.json").read_text())
    try:
        os.kill(state["pid"], 0)
        state["pipeline_alive"] = Path(f"/proc/{state['pid']}/stat").read_text().split()[2] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        state["pipeline_alive"] = False
    for name, path in (("collection", ROOT / "artifacts/hiking_v1/status.json"),
                       ("training", EXPERIMENT / "training/status.json"),
                       ("gpu_smoke", EXPERIMENT / "gpu_smoke/status.json")):
        if path.exists():
            state[name] = json.loads(path.read_text())
    for name in ("control", "jepa", "iit"):
        path = EXPERIMENT / f"training/{name}_history.json"
        if path.exists():
            history = json.loads(path.read_text())
            state.setdefault("completed_epochs", {})[name] = len(history)
            if history:
                state.setdefault("latest_validation_mae_cm", {})[name] = history[-1]["validation"]["all"]["mae_m"] * 100
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
