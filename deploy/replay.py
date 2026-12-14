"""On-device inference check using recorded MuJoCo sensors, without ROS or MuJoCo."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .g1 import Inference, State, rotation


def replay(root, device):
    torch.set_num_threads(1)
    config = json.loads((root / "summary.json").read_text())
    with np.load(root / "rollout.npz", allow_pickle=False) as saved:
        trace = dict(saved)
    model = Inference(device, config["delay"])
    times = []
    errors = {k: [] for k in ("action", "feet_map", "height", "support_probability")}
    for i, qpos in enumerate(trace["qpos"]):
        state = State(
            rotation(qpos[3:7]), *[trace[name][i] for name in ("angular", "linear", "q", "dq")]
        )
        start = time.perf_counter()
        command = trace["command"][i] if "command" in trace else config["command"]
        result = model.step(trace["metres"][i], state, command)
        times.append((time.perf_counter() - start) * 1000)
        for key in errors:
            errors[key].append(abs(result[key] - trace[key][i]))
    summary = {
        "device": device,
        "frames": len(times),
        "p50_p95_ms": np.percentile(times[min(36, len(times) - 1) :], [50, 95]).tolist(),
        "mean_max_abs": {k: [float(np.mean(v)), float(np.max(v))] for k, v in errors.items()},
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    if not np.allclose(errors["action"], 0, atol=0.005):
        raise RuntimeError("Action deviation exceeds replay tolerance (0.005 policy units)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory with rollout.npz and summary.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    replay(args.root, args.device)
