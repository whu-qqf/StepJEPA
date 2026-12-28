"""Matched FP32 evaluation of the baseline and both B-chain probes."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--suite", choices=("probe", "stairs", "sparse", "flat"), required=True
)
parser.add_argument(
    "--preview",
    action="store_true",
    help="Use smoke checkpoints to exercise the measurement path",
)
parser.add_argument("--wall-probe", action="store_true")
parser.add_argument("--reps", type=int, required=True)
parser.add_argument(
    "--deployment-actuator-emulation", action="store_true", required=True
)
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import numpy as np
import torch
from isaaclab_tasks.utils import load_cfg_from_registry
from common import make_env_and_policy
from fpm.guidewalk_policy import load_guidewalk_student

from courses import schedule, configure, assign
from experiments.bf_b.b_measure import Recorder

D = Path(os.environ["D"])
S = Path(os.environ["S"])
CK = Path(os.environ["CK"])


@torch.no_grad()
def run(env, rows, doc):
    u = env.unwrapped
    assign(u, rows)
    asset = u.scene["robot"]
    t = env.substep_diagnostics.term
    p = t.field_drive
    assert asset.joint_names == doc["wys_names"] == t._joint_names
    assert float(t._scale) == 0.25
    q0 = torch.tensor(doc["poses"]["Q0"]["wys_rad"], device=u.device)
    torch.testing.assert_close(q0, asset.data.default_joint_pos[0], rtol=0, atol=1e-7)
    print("Q0", q0.shape, asset.data.default_joint_pos[0])
    info = dict(
        names=asset.joint_names,
        q0=asset.data.default_joint_pos[0].tolist(),
        kp=asset.data.joint_stiffness[0].tolist(),
        kd=asset.data.joint_damping[0].tolist(),
        effort=asset.data.joint_effort_limits[0].tolist(),
        hard=asset.data.joint_pos_limits[0].tolist(),
        soft=asset.data.soft_joint_pos_limits[0].tolist(),
    )
    # Slot 4 is used only to select the fixed-delay schedule and set field PD.
    full = torch.tensor([r[1] == 4 for r in rows], device=u.device)
    for key, field, setter in (
        ("kp", asset.data.joint_stiffness, asset.write_joint_stiffness_to_sim),
        ("kd", asset.data.joint_damping, asset.write_joint_damping_to_sim),
    ):
        setter(torch.where(full[:, None], getattr(p, key), field))
    info["field_kd"] = asset.root_physx_view.get_dof_dampings()[full.cpu()][0].tolist()
    info["field_kp"] = asset.root_physx_view.get_dof_stiffnesses()[full.cpu()][
        0
    ].tolist()
    np.testing.assert_allclose(info["field_kd"], p.kd.cpu().numpy(), atol=1e-5)
    np.testing.assert_allclose(info["field_kp"], p.kp.cpu().numpy(), atol=1e-5)
    (args.out / "plant.json").write_text(json.dumps(info, indent=2))
    env.evaluation_occlusion = 0
    env.cached = None
    obs, _ = env.reset()
    env.depth_term._num_delayed_frames.fill_(1)
    torch.testing.assert_close(t._offset, asset.data.default_joint_pos, rtol=0, atol=0)
    assert not env.bev_bf16 and not hasattr(env, "_eq_fpm")
    models = {"BEV": CK}
    if args.wall_probe:
        ref = D.parent / "bev_full_b_clearance_600/BF-B-BC2/stage2_100.pt"
        assert (
            hashlib.sha256(ref.read_bytes()).hexdigest()
            == "8b5b8c6f4c81627059e039935c5a19bfa257ff74db680ed9e8ceb7890a0c977b"
        )
        models["BF-B-BC2_100"] = ref
        models["BF-R1-SW1416"] = D / "probe_r1_sw1416/stage2_100.pt"
    for bc in () if args.wall_probe else (2, 0):
        arm = "BF-R2-BC2" if bc else "BF-R2-BC0-Stair"
        if args.preview:
            models[arm + "_5"] = D / f"smoke{bc}" / "stage2_final.pt"
        else:
            models.update(
                {f"{arm}_{i}": D / arm / f"stage2_{i}.pt" for i in range(100, 601, 100)}
            )
    students = [
        load_guidewalk_student("bev_full", ck, obs, 29, u.device)
        for ck in models.values()
    ]
    steps = dict(flat=800, stairs=600, sparse=1600, probe=350)[args.suite]
    if args.preview and args.suite == "sparse":
        steps = 180
    rec = Recorder(env, rows, args.out, steps, args.suite in ("stairs", "probe"))
    rec.labels = list(models)
    env.field_scan = rec.scan
    fixed = torch.tensor([r[2] for r in rows], device=u.device)
    assert (fixed >= 0).all()
    variants = 10
    groups = len(rows) // (len(models) * variants * args.reps)
    for key, x in (
        ("q", asset.data.joint_pos),
        ("root", asset.data.root_state_w),
        ("state", env.states[-1]),
        ("coarse", env.closed_loop_coarse[-1]),
        ("obs", obs["student"]),
    ):
        block = x.reshape(len(models), groups, variants, args.reps, -1)
        diff = (block - block[:1, :, :1]).abs().amax().item()
        print("initial pair delta", key, diff)
        assert diff < 1e-5
    for step in range(steps):
        t._episode_delay.copy_(fixed)
        a = torch.cat(
            [
                student.act_inference({"student": batch})
                for student, batch in zip(students, obs["student"].chunk(len(models)))
            ]
        )
        obs, _, done, _ = env.step(a)
        rec.active &= ~done.reshape(-1).bool()
        if step % 100 == 0 or step == steps - 1:
            print(
                "step",
                step + 1,
                steps,
                "active",
                rec.active.sum().item(),
                "latch",
                rec.protect.latched.sum().item(),
                "hard",
                rec.protect.hard.sum().item(),
                "target error",
                rec.guard_error.item(),
                "contacts",
                rec.contact.total.item() if rec.contact else 0,
                "max_count",
                rec.contact.max_count.item() if rec.contact else 0,
                flush=True,
            )
    assert not rec.clip.any()
    rec.save()


def main():
    assert (
        hashlib.sha256(CK.read_bytes()).hexdigest()
        == "1c4e49c63f0cb4dff0d952dd22d780e884e021c8466ca8f1cdd9e94800e406af"
    )
    args.out.mkdir(exist_ok=False, parents=True)
    rows = schedule(args.suite, args.reps)
    rows = [
        r for r in rows if r[1] == 4 and r[2] >= 0 and r[0] not in ("up110", "up130")
    ] * (3 if args.preview or args.wall_probe else 13)
    task = "FPM-G1-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    configure(cfg, agent, rows)
    env, _, _ = make_env_and_policy(
        task,
        cfg,
        agent,
        str(S / "stepjepa/weights/wys_teacher/model_30000.pt"),
        args.device,
        bev_checkpoint=str(S / "deploy/stepjepa/weights/bev_sru_checkpoint.pt"),
        closed_loop_mode="bev_full",
        wys_actor_encoding=True,
        equivariant_fpm=False,
        field_position=True,
        field_rate=False,
        field_envelope=False,
        field_effort=True,
        substep_action_delay=True,
        action_delay_jitter=0.0,
        action_delay_max_ms=30.0,
        deployment_actuator_emulation=args.deployment_actuator_emulation,
        field_profile=str(D / "inputs/profile.json"),
    )
    try:
        run(env, rows, json.loads((D / "inputs/eval-inputs.json").read_text()))
        print("PASS", args.suite)
    finally:
        env.close()


try:
    main()
except BaseException:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close()
