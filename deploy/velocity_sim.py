"""CPU MuJoCo rollouts for supervised velocity estimation and closed-loop comparisons."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .fetch_g1 import DEFAULT_DIR
from .g1 import DT, Q0, Inference, State, rotation
from .sim2sim import Camera, scene
from .stand import Handoff, Stand
from .velocity import FORMAT, VelocityEstimator, features


def com_velocity(m, d, base):
    # Free joint translation is in world axes, rotation in pelvis axes.
    return base.inv().apply(d.qvel[:3]) + np.cross(d.qvel[3:6], m.body("pelvis").ipos)


def scenario(seed, kind, steps):
    rng = np.random.default_rng(seed)
    stairs = kind in ("stairs", "high")
    rise = rng.uniform(0.12, 0.155) if kind == "high" else rng.uniform(0.06, 0.12)
    tread = rng.uniform(0.35, 0.47)
    friction = rng.uniform(0.55, 1.2)
    delay = int(rng.integers(2))
    commands = np.zeros((steps, 3))
    if stairs:
        commands[:, 0] = rng.uniform(0.56, 0.91)
        commands[:, 1:] = rng.uniform(-0.035, 0.035, 2)
    elif kind == "handoff":
        commands[steps // 4 : 2 * steps // 3, 0] = rng.uniform(0.3, 0.8)
    elif kind == "stop":
        commands[: steps // 3, 0] = rng.uniform(0.35, 0.85)
        commands[2 * steps // 3 :, 0] = rng.uniform(0.3, 0.75)
    else:
        for k in range(0, steps, 80):
            cmd = rng.uniform([0.1, -0.18, -0.8], [1, 0.18, 0.8])
            if kind == "flat":
                cmd[1:] = 0
            commands[k : k + 80] = cmd
    return (4 if stairs else 0, rise, tread, friction, delay, commands)


def init_worker(weights):
    global policies, estimator
    torch.set_num_threads(1)
    policies = {}
    estimator = VelocityEstimator(weights) if weights else None


def rollout(job):
    seed, kind, steps, mode, output = job
    stairs, rise, tread, friction, delay, commands = scenario(seed, kind, steps)
    m, d, ids, motors = scene(DEFAULT_DIR / "g1.xml", stairs, rise, tread)
    m.geom_friction[:, 0] = friction
    camera = Camera(m)
    if delay not in policies:
        policies[delay] = Inference("cpu", delay)
    policy = policies[delay]
    policy.reset()
    handoff = Handoff(Stand()) if kind == "handoff" else None
    if estimator:
        estimator.reset()
    q_idx, dq_idx = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
    if mode == "noisy":
        # Stress only the estimator input. Keep other policy observations unchanged.
        rng = np.random.default_rng(seed + 500000)
        bias = rng.normal(size=67) * ([0.015] * 3 + [0.008] * 3 + [0.2] * 3 + [0.004] * 29 + [0.02] * 29)
        noise = rng.normal(size=(steps, 67)) * (
            [0.02] * 3 + [0.003] * 3 + [0.45] * 3 + [0.002] * 29 + [0.10] * 29
        )
    rows = []
    fell = False
    previous_imu = None
    for k, command in enumerate(commands):
        mj.mj_forward(m, d)
        base = rotation(d.qpos[3:7])
        truth = com_velocity(m, d, base)
        state = State(
            base,
            d.sensor("imu-pelvis-angular-velocity").data.copy(),
            None,
            d.qpos[q_idx],
            d.qvel[dq_idx],
        )
        x = features(state, d.sensor("imu-pelvis-linear-acceleration").data)
        if mode == "noisy":
            x += bias + noise[k]
            x[3:6] /= np.linalg.norm(x[3:6])
            imu = x[:9].copy()
            if previous_imu is not None:
                x[:9] = previous_imu
            previous_imu = imu
        if mode in ("estimated", "noisy"):
            state.linear = estimator.step(x, d.time)
        elif mode == "zero":
            state.linear = np.zeros(3)
        else:
            state.linear = truth
        depth = camera.capture(m, d)
        if handoff:
            walk = steps // 4 <= k < 2 * steps // 3
            target = handoff.target(policy, (depth, state, state, 0), command, walk)
        else:
            target = Q0 + 0.25 * policy.step(depth, state, command)["action"]
        rows.append((x, truth, state.linear, d.qpos[:3].copy(), base.as_matrix()[2, 2]))
        d.ctrl[motors] = target
        mj.mj_step(m, d, nstep=round(DT / m.opt.timestep))
        if not np.isfinite(d.qpos).all() or abs(d.time - DT * (k + 1)) > 1e-6:
            raise RuntimeError(f"invalid physics time or pose for {seed}")
        if d.qpos[2] < 0.42 or rotation(d.qpos[3:7]).as_matrix()[2, 2] < 0.5:
            fell = True
            break
    x, y, v, xyz, up = [np.asarray(a, dtype=np.float32) for a in zip(*rows)]
    filename = f"{kind}_{seed}_{mode}.npz"
    np.savez_compressed(
        output / filename,
        x=x,
        y=y,
        used=v,
        xyz=xyz,
        up=up,
        command=commands[: len(x)],
        dt=DT,
        format=FORMAT,
    )
    return dict(
        seed=seed,
        terrain=kind,
        mode=mode,
        file=filename,
        steps=len(x),
        fall=fell,
        rise=rise if stairs else 0,
        tread=tread,
        friction=friction,
        delay=delay,
        final_xyz=d.qpos[:3].tolist(),
        travel=float(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum()),
        beyond_top=bool(not fell and d.qpos[0] > 1.2 + 3 * tread and d.qpos[2] > 0.55 + stairs * rise)
        if stairs
        else None,
        mae=np.abs(v - y).mean(0).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--weights", type=Path, help="Run matched truth / estimated / noisy / zero test episodes"
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    if min(args.steps, args.workers, args.count) < 1 or (args.weights and not args.weights.is_file()):
        p.error("Check counts and weights")
    if args.weights:
        VelocityEstimator(args.weights)
    kinds = ("flat", "turn", "stairs", "high", "stop", "handoff")
    modes = ("truth", "estimated", "noisy", "zero") if args.weights else ("truth",)
    jobs = [
        (args.seed + i, kinds[i % len(kinds)], args.steps, mode, args.out)
        for i in range(args.count)
        for mode in modes
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with get_context("spawn").Pool(
        args.workers, initializer=init_worker, initargs=(args.weights,)
    ) as pool:
        for row in pool.imap(rollout, jobs):
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(f"{len(rows)}/{len(jobs)}, falls={sum(r['fall'] for r in rows)}", flush=True)
    (args.out / "episodes.json").write_text(json.dumps(rows, indent=2) + "\n")
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        stairs = [r for r in subset if r["beyond_top"] is not None]
        print(
            mode,
            "frames",
            sum(r["steps"] for r in subset),
            "falls",
            sum(r["fall"] for r in subset),
            "beyond top",
            sum(r["beyond_top"] for r in stairs),
            "/",
            len(stairs),
        )


if __name__ == "__main__":
    main()
