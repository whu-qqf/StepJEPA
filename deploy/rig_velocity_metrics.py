"""Offline paired velocity-source metrics. Replay the same observations for every estimator."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .rig_sim import (
    DT,
    Q0,
    SERVO,
    STRIDE,
    WARMUP,
    RigVelocity,
    SimVelocityFilter,
    State,
    features,
    rotation,
)
from .rig_velocity_study import METHODS, trials


def predict(source, tau, z):
    if source == "gru":
        model = RigVelocity(Path(__file__).with_name("velocity.pt"))
        rest = State(rotation([1, 0, 0, 0]), np.zeros(3), np.zeros(3), Q0, np.zeros(29))
        warm = features(rest, [0, 0, 9.81])
        for i in range(-WARMUP, 0):
            model.step(warm, i * DT)
        return np.array(
            [model.step(x, i * DT) for i, x in enumerate(z["estimator_features"])]
        )
    v = z["odom_input"]
    if source == "com":
        v = v + np.cross(z["odom_omega"], z["lever"])
    filt = SimVelocityFilter(tau)
    return np.array([filt.update(row) for row in v])


def rms(x):
    return float(np.mean(x**2) ** 0.5)


def score(z, method):
    d = z["drive"]
    v = z["linear"]
    angular = z["angular"]
    q = z["qpos"]
    window = round(2 / SERVO)
    cmd = z["setpoint"]
    unlocked = d["zero_latched"] == 0
    start = slice(window, None)
    active = (cmd[:, 0] > 0) & unlocked
    yaw = (cmd[:, 1] != 0) & unlocked
    out = dict(
        joint_rms=rms(d["velocity"][start, :15]),
        pelvis_rms=rms(np.linalg.norm(v[start, :2], axis=1)),
        gyro_rms=rms(np.linalg.norm(angular[start], axis=1)),
        drift=float(np.linalg.norm(q[-1, :2] - q[window, :2])),
        forward_m=float(SERVO * v[active, 0].sum()),
        mean_vx=float(v[active, 0].mean()) if active.any() else None,
        yaw_mae=float(abs(angular[yaw, 2] - cmd[yaw, 1]).mean()) if yaw.any() else None,
    )
    on = np.flatnonzero(np.any(cmd != 0, axis=1))
    if len(on) and len(cmd) >= on[-1] + 1 + window and unlocked.all():
        stop = on[-1] + 1
        out["stop_max_m"] = float(
            np.linalg.norm(q[stop:, :2] - q[stop, :2], axis=1).max()
        )
        out["residual_mps"] = float(np.linalg.norm(v[-window:, :2], axis=1).mean())
    out.setdefault("stop_max_m", None)
    out.setdefault("residual_mps", None)
    est = predict(*METHODS[method], z)
    np.testing.assert_allclose(est, z["policy"]["linear"], atol=2e-6)
    return out


def replay_scores(z):
    # Truth only enters the score. All estimators see sensor inputs at the original decision time.
    truth = (z["linear"] + np.cross(z["angular"], z["lever"]))[::STRIDE]
    select = np.arange(len(truth)) >= round(2 / DT)
    for method, args in METHODS.items():
        pred = predict(*args, z)[: len(truth)]
        err = pred[select] - truth[select]
        yield dict(
            method=method,
            mae_xyz=float(abs(err).mean()),
            mae_xy=float(abs(err[:, :2]).mean()),
            vx_rmse=rms(err[:, 0]),
            vy_rmse=rms(err[:, 1]),
            vz_rmse=rms(err[:, 2]),
        )


def save(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(root):
    torch.set_num_threads(1)
    closed = []
    paired = []
    actors = set()
    profiles = set()
    for case, folder, _, _, rate, seed in trials(None, root):
        j = json.loads((folder / "result.json").read_text())
        rig, method = folder.parent.name.split("_", 1)
        task, scenario, _ = case.name.split("_")
        cfg = j["config"]
        actors.add(cfg["actor"])
        if rig == "aligned":
            profiles.add(cfg["profile_hash"])
        if (
            cfg["case"] != json.loads(json.dumps(vars(case)))
            or cfg["fixture_rate"] != rate
            or cfg["seed"] != seed
            or len(actors) != 1
            or len(profiles) != 1
        ):
            raise ValueError(f"Unpaired trial {folder}")
        info = dict(rig=rig, task=task, scenario=scenario, seed=seed)
        latch = j["zero_latch_s"]
        with np.load(folder / "trace.npz", allow_pickle=False) as z:
            closed.append(
                dict(
                    **info,
                    method=method,
                    end=j["termination"],
                    latch_after_command_s=None if latch is None else round(latch - 2, 3),
                    first=next(iter(j["events"]), ""),
                    peak_deg=j["tilt_deg_max"],
                    **score(z, method),
                )
            )
            if rig == "fixture" and method == "raw":
                if j["termination"] != "duration" or latch is not None:
                    raise ValueError(f"Incomplete replay reference {case.name}")
                paired.extend(dict(**info, **row) for row in replay_scores(z))
    save(closed, root / "closed_loop.csv")
    save(paired, root / "shared_replay.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
