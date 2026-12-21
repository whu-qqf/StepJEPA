"""Read-only CPU analysis of B frames. No robot, middleware, simulator or file output."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

B = "0257210d7579b441b9bae5188980ae8794fb332f99835cfe05276f0a6cda1600"
A = "9bc7e6fb3c564001f867b826028b3da49603c1d61f6cf9c1ef0787a0e1758e1e"
WINDOWS = ((0, 125), (700, 825), (1450, 1600))
UPPER = np.degrees(0.5236)  # comparison with historical profile only


def require(test, message):
    if not test:
        raise ValueError(message)


def load_actor(path, expected):
    import io
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "Actor hash mismatch")
    return torch.jit.load(io.BytesIO(data), map_location="cpu").eval()


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return [(int(i), int(j - 1)) for i, j in edges.reshape(-1, 2)]


def describe(action, offset):
    require(np.isfinite(action).all(), "Non-finite action")
    left = np.degrees(-0.22 + 0.25 * action[:, 13].astype(np.float64))
    return dict(peak_deg=round(float(left.max()), 4), peak_frame=int(left.argmax()) + offset,
                above_upper=int((left > UPPER).sum()), above_90=int((left > 90).sum()))


def branch(net, rows, condition):
    # First historical input is recorded. Only later rows receive branch output.
    out = []
    for row in rows:
        x = row.clone()
        if out:
            x[67:96] = out[-1]
        if condition == "zero_history":
            x[67:96] = 0
        elif condition == "cap_left_history":
            x[67 + 13].clamp_(max=(0.5236 + 0.22) / 0.25)
        elif condition == "knees_q0":
            x[9 + 9:9 + 11] = 0.4
        elif condition == "fixed_features":
            x[99:] = rows[0, 99:]
        elif condition == "fixed_body":
            x[:67] = rows[0, :67]
        elif condition == "fixed_both":
            x[:67] = rows[0, :67]
            x[99:] = rows[0, 99:]
        elif condition != "recursive":
            raise ValueError(condition)
        out.append(net(x[None])[0].clone())
    return torch.stack(out).numpy()


@torch.inference_mode()
def analyze(raw, action, net, other=None):
    rows = torch.from_numpy(raw)
    replay = torch.cat([net(row[None]) for row in rows]).numpy()
    require(replay.shape == action.shape and np.isfinite(replay).all(), "Replay invalid")
    err = float(np.max(np.abs(replay - action)))
    require(np.allclose(replay, action, atol=1e-4, rtol=1e-4), f"Replay mismatch {err}")
    left = np.degrees(-0.22 + 0.25 * action[:, 13].astype(np.float64))
    report = dict(recorded=describe(action, 0), replay_max_abs=err,
                  events90=intervals(left > 90), windows={})
    for start, end in WINDOWS:
        part = rows[start:end]
        recorded = action[start:end]
        stats = {"recorded": describe(recorded, start)}
        for key in ("recursive", "knees_q0", "zero_history", "cap_left_history",
                    "fixed_features", "fixed_body", "fixed_both"):
            v = branch(net, part, key)
            stats[key] = describe(v, start)
            if key == "recursive":
                stats[key]["max_abs_action_error"] = float(np.max(np.abs(v - recorded)))
        if other is not None:
            one = torch.cat([other(row[None]) for row in part]).numpy()
            stats["A_recorded_history"] = describe(one, start)
            stats["A_recursive"] = describe(branch(other, part, "recursive"), start)
        report["windows"][f"{start}:{end}"] = stats
    return report


def main(args):
    require(len(args) in (1, 2), "Usage: actor_probe.py B_RESULT_DIR [A_ACTOR_TS]")
    root = Path(args[0])
    net = load_actor(root / "weights/actor.ts", B)
    other = load_actor(args[1], A) if len(args) == 2 else None
    with np.load(root / "frames.npz", allow_pickle=False) as data:
        raw, action, q0 = data["actor_raw"], data["action"], data["Q0"]
        names = data["names"].tolist()
        require(raw.shape == (3000, 299) and action.shape == (3000, 29), "Frame shape")
        require(raw.dtype == action.dtype == np.float32, "Unexpected dtype")
        require(np.isfinite(raw).all() and np.isfinite(action).all(), "Non-finite data")
        require([names[i] for i in (9, 10, 13)] == [
            "left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint"], "Order")
        require(np.allclose(q0[[9, 10, 13]], [.4, .4, -.22], rtol=0, atol=1e-7), "Q0")
        require(np.array_equal(raw[:, 9:38], data["q"]), "Joint observations")
        require(not raw[:, :3].any() and not raw[:, 96:99].any(), "Not stationary mode")
        require(not raw[0, 67:96].any() and np.array_equal(raw[1:, 67:96], action[:-1]),
                "History continuity")
    report = analyze(raw, action, net, other)
    require(report["events90"] == [(57, 67), (1537, 1546)]
            and report["recorded"]["peak_frame"] == 1542
            and abs(report["recorded"]["peak_deg"] - 132.658) < .002, "Unexpected run")
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(sys.argv[1:])
