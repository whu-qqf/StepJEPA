"""CPU replay of the single-policy field chain, with a 2 ms packet clock."""

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import flat_mj as f
from deploy.control import to_sdk
from fpm.field_drive import profile
from summarize import write

D = Path(os.environ["D"])
V = D / "evaluation"
OUT = V / "mj_cases"
DOC = profile(D / "inputs/profile.json")
NAMES = f.SDK_NAMES
LO, HI, KP, KD, RATE, BUDGET, SPEED = np.array(
    [
        [DOC["joints"][n][k] for n in NAMES]
        for k in "lo hi kp kd rate effort speed".split()
    ]
)
SIX = [
    NAMES.index(side + "_" + joint + "_joint")
    for joint in ("knee", "ankle_pitch", "ankle_roll")
    for side in ("left", "right")
]
SCENES = ["stand"] + [
    f"{mode}_{speed:.2f}"
    for mode in ("straight", "stop")
    for speed in (0.18, 0.30, 0.50, 0.60)
]
MODELS = ["E0"] + [f"F1_{i}" for i in range(100, 501, 100)]


def run(case):
    name, scene, delay, guard = case
    strict = guard == "strict"
    assert delay % 2 == 0 and f.DT == 0.02
    f.g1.BUNDLE = V / name / "sim_bundle"
    sha = hashlib.sha256((f.g1.BUNDLE / "actor.ts").read_bytes()).hexdigest()
    file = OUT / ("_".join(map(str, case)) + ".json")
    if file.exists():
        cached = json.loads(file.read_text())
        assert cached["actor_sha"] == sha
        return cached
    m, d, _, _ = f.scene(f.DEFAULT_DIR / "g1.xml", 0, 0.1, 0.38)
    m.opt.timestep = 0.002
    ids = np.array([m.joint(n).id for n in NAMES])
    motors = np.array([m.actuator(n).id for n in NAMES])
    m.actuator_gainprm[motors, 0] = KP
    m.actuator_biasprm[motors, 1] = -KP
    m.actuator_biasprm[motors, 2] = -KD
    q = m.jnt_qposadr[ids]
    dq = m.jnt_dofadr[ids]
    torso = m.body("torso_link").id
    inference = f.Inference("cpu", 1, fast=False)
    camera = f.FlatCamera(m)
    sent = goal = to_sdk(f.g1.Q0).astype(float)
    np.testing.assert_allclose(sent, d.qpos[q], atol=1e-6)
    stopped = scene.startswith("stop")
    speed = 0 if scene == "stand" else float(scene.split("_")[1])
    ticks = 6000 if scene.startswith("straight") else 8000
    cmd = np.zeros(3, dtype=np.float32)
    latch = blocked = hard = fall = drop = False
    trip = sat = None
    pending = None
    velocities = []
    positions = []
    yaw = []
    gyro = []
    faults = []
    unsafe = False
    for i in range(ticks):
        if i % 10 == 0:
            f.mj.mj_forward(m, d)
            base = f.rotation(d.qpos[3:7])
            cmd[0] = 0 if i < 1000 or (stopped and i >= 6000) or latch else speed
            state = f.State(
                base,
                d.qvel[3:6],
                base.inv().apply(d.qvel[:3]),
                d.qpos[q][f.WYS_FROM_SDK],
                d.qvel[dq][f.WYS_FROM_SDK],
            )
            action = inference.propose(camera.capture(m, d), state, cmd)["action"]
            pending = np.clip(to_sdk(f.g1.Q0 + 0.25 * action), LO, HI)
        if pending is not None and i % 10 == delay // 2:
            goal = pending
            pending = None
            inference.commit(action)
            saturated = ((goal <= LO) | (goal >= HI)).any()
            if latch:
                sat = (i if sat is None else sat) if saturated else None
                blocked |= bool(unsafe and sat is not None and i - sat >= 250)
        a = d.qpos[q]
        v = d.qvel[dq]
        limited = np.clip(
            sent + np.clip(goal - sent, -0.002 * RATE, 0.002 * RATE), LO, HI
        )
        lo = np.maximum(LO, a + (KD * v - BUDGET) / KP)
        hi = np.minimum(HI, a + (KD * v + BUDGET) / KP)
        target = np.where(lo <= hi, np.clip(limited, lo, hi), limited)
        pd_fault = (np.abs((target - a) * KP - KD * v) > BUDGET + 0.001).any()
        if not (strict and pd_fault):
            sent = target
        d.ctrl[motors] = sent
        f.mj.mj_step(m, d)
        a = d.qpos[q]
        v = abs(d.qvel[dq])
        velocities.append(v)
        positions.append(d.qpos[:2].copy())
        w, x, y, z = d.qpos[3:7]
        up = 1 - 2 * (x * x + y * y)
        yaw.append(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        gyro.append(np.linalg.norm(d.cvel[torso, :2]))
        excursion = bool(
            (
                (v > SPEED)
                | (a < LO - 0.01)
                | (a > HI + 0.01)
                | (abs(d.actuator_force[motors]) > BUDGET)
            ).any()
        )
        unsafe = excursion or v.max() >= 0.30
        hard |= bool(
            pd_fault
            or up < np.cos(DOC["tilt"])
            or np.linalg.norm(d.qvel[3:6]) > DOC["gyro"]
            or abs(a).max() > 6
        )
        faults.append(excursion or hard)
        if strict and excursion and not latch and not hard:
            latch = True
            trip = i
            drop = pending is not None
            pending = None
            goal = a.copy()
        if latch and excursion and i - trip >= 250:
            blocked = True
        fall = bool(up < np.cos(0.7) or d.qpos[2] < 0.42)
        if (hard and strict) or fall:
            break
    v = np.asarray(velocities)
    pos = np.asarray(positions)
    assert (
        np.isfinite(v).all()
        and np.isfinite(pos).all()
        and abs(len(v) * 0.002 - d.time) < 1e-6
    )
    hits = np.flatnonzero((v > 10).any(1))
    end = min(len(v) - 1, 5999)
    vx = (
        float((pos[end, 0] - pos[999, 0]) / ((end - 999) * 0.002))
        if end > 999
        else None
    )
    row = dict(
        arm=name,
        scene=scene,
        delay_ms=delay,
        guard=guard,
        actor_sha=sha,
        ticks=len(v),
        dt_ms=2,
        depth_ms=20,
        success=int(len(v) == ticks and not fall and not (strict and hard)),
        protect=int(any(faults)),
        safe_guard=int(len(v) == ticks and not fall and not any(faults)),
        latched=int(latch),
        hard=int(hard),
        blocked=int(blocked),
        drop=int(drop),
        fall=int(fall),
        vx=vx,
        y=float(pos[-1, 1]),
        yaw_deg=float(np.rad2deg(np.unwrap(yaw)[-1])),
        start_ankle=int((v[1000:1500, SIX[2:]] > 10).any()),
        early_speed=int((v[1000:1500] > 10).any()),
        first_joint=NAMES[np.flatnonzero(v[hits[0]] > 10)[0]] if len(hits) else "",
        first_speed_ms=2 * int(hits[0] + 1) if len(hits) else None,
        over10=float((v > 10).any(1).mean()),
        six_peak=float(v[:, SIX].max()),
        stop_dx=float(pos[-1, 0] - pos[5999, 0])
        if stopped and len(v) >= 7000
        else None,
        torso_stop_rms=float(np.sqrt(np.mean(np.square(gyro[6000:]))))
        if stopped and len(v) >= 7000
        else None,
        **{NAMES[j] + "_peak": float(v[:, j].max()) for j in SIX},
    )
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(file)
    print(case, len(v), vx, flush=True)
    return row


if __name__ == "__main__":
    f.torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if "--probe" in sys.argv:
        print(run(("E0", "stop_0.50", 14, "strict")))
        print(run(("E0", "stop_0.50", 14, "shadow")))
    else:
        with ProcessPoolExecutor(max_workers=6) as pool:
            results = list(
                pool.map(
                    run, product(MODELS, SCENES, (0, 4, 6, 8, 14), ("shadow", "strict"))
                )
            )
        assert len(results) == 540
        write(V / "mujoco.csv", results)
