"""Forward traversal success through a 1.3 m corridor over 3 wall types and 13 floors."""

import argparse
import sys
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-G1-Validate-Corridor-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--distilled", type=Path)
parser.add_argument("--output", type=Path)
parser.add_argument("--rounds", type=int, default=4, help="Episodes per robot.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=611)
parser.add_argument("--save_results", action="store_true")
parser.add_argument("--closed-loop-student", type=Path)
parser.add_argument("--closed-loop-mode", choices=("elev_support", "elev_only", "depth8_only"))
parser.add_argument("--bev-checkpoint", type=Path,
                    help="Frozen BEV-SRU checkpoint required for elevation-based closed-loop students.")
parser.add_argument("--depth-occlusion", type=int, choices=(0, 50), default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if bool(args_cli.closed_loop_student) != bool(args_cli.closed_loop_mode):
    parser.error("--closed-loop-student and --closed-loop-mode must be supplied together")
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app


import numpy as np
import torch
from common import make_env_and_policy

from isaaclab_tasks.utils.hydra import hydra_task_config

from fpm.terrains import CORRIDOR_FLOOR_CATEGORY, CORRIDOR_FLOORS, CORRIDOR_TERRAIN_NAMES


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    goal = env_cfg.terminations.reached_goal.params["distance"]
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    if args_cli.closed_loop_student:
        from fpm.guidewalk_policy import load_guidewalk_student

        mode = args_cli.closed_loop_mode
        if mode != "depth8_only" and args_cli.bev_checkpoint is None:
            parser.error("--bev-checkpoint is required for elevation-based closed-loop students")
        bev_checkpoint = str(args_cli.bev_checkpoint) if args_cli.bev_checkpoint else None
        env, _, _ = make_env_and_policy(
            args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device,
            bev_checkpoint=bev_checkpoint, closed_loop_mode=mode,
        )
        env.evaluation_occlusion = args_cli.depth_occlusion
        env.cached = None
        obs, _ = env.reset()
        student = load_guidewalk_student(mode, args_cli.closed_loop_student, obs,
                                         env.num_actions, env.device)
        policy = student.act_inference
        run_dir = str(args_cli.output.parent if args_cli.output else args_cli.closed_loop_student.parent)
    elif args_cli.distilled is None:
        env, policy, run_dir = make_env_and_policy(args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device)
    else:
        from fpm.foothold_policy import WYSPatchStudent

        config = json.loads((args_cli.distilled / "config.json").read_text())
        mode = config.get("student_mode", "gated")
        frames = config.get("visual_frames", 1)
        iteration = config["iterations"]
        reconstructor = None if mode == "depth8_only" else str(args_cli.distilled / f"reconstructor_{iteration}.pt")
        env, _, _ = make_env_and_policy(
            args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device,
            elev_checkpoint=reconstructor, distillation=True, gated_fpm=True,
            wys_patches=True, full_height=config["full_height"], visual_frames=frames, student_mode=mode,
        )
        env.evaluation_occlusion = 0
        student = WYSPatchStudent(
            env.get_observations(), {"policy": ["student"], "critic": ["critic"]}, env.num_actions,
            actor_hidden_dims=[512, 256, 128], full_height=config["full_height"],
            gate_mode=config.get("gate_mode", "softmax"), visual_frames=frames, student_mode=mode,
        ).to(env.device)
        checkpoint = args_cli.distilled / f"student_{iteration}.pt"
        student.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        policy = student.eval().act_inference
        run_dir = args_cli.distilled
    u = env.unwrapped
    dev, n = u.device, u.num_envs
    terrain = u.scene.terrain
    n_types = len(CORRIDOR_TERRAIN_NAMES)
    variant = torch.arange(n, device=dev) * n_types // n
    terrain.terrain_types = variant.long()
    terrain.terrain_levels = torch.zeros_like(variant).long()
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    u.scene.env_origins[:] = terrain.env_origins
    env.reset()

    z_spawn = u.scene["robot"].data.root_pos_w[:, 2].clone()
    tm = u.termination_manager
    round_steps = int(round(u.max_episode_length)) + 20
    rec = {k: [] for k in ("variant", "v_cmd", "dist", "fell", "reached")}

    with torch.inference_mode():
        for rnd in range(args_cli.rounds):
            if rnd:
                env.reset()
            obs = env.get_observations()
            origin_y = u.scene["robot"].data.root_pos_w[:, 1].clone()
            v_cmd = u.command_manager.get_command("base_velocity")[:, 0].abs().clone()
            best = torch.zeros(n, device=dev)
            fell = torch.zeros(n, dtype=torch.bool, device=dev)
            reached = torch.zeros(n, dtype=torch.bool, device=dev)
            done_any = torch.zeros(n, dtype=torch.bool, device=dev)
            for t in range(round_steps):
                obs, _, dones, _ = env.step(policy(obs))
                pos = u.scene["robot"].data.root_pos_w
                best = torch.where(done_any, best, torch.maximum(best, pos[:, 1] - origin_y))
                if rnd == 0 and t == 0 and int(((pos[:, 2] - z_spawn) < -0.3).sum()) > n // 2:
                    raise RuntimeError("Robots are falling through the terrain: terrain collision mesh is missing.")
                if dones.any():
                    fell |= tm.get_term("bad_orientation").view(-1) & ~done_any
                    reached |= tm.get_term("reached_goal").view(-1) & ~done_any
                    done_any |= dones.view(-1).bool()
                if bool(done_any.all()):
                    break
            for k, v in (("variant", variant), ("v_cmd", v_cmd), ("dist", best), ("fell", fell), ("reached", reached)):
                rec[k].append(v.cpu().numpy())
            print(f"[INFO] round {rnd + 1}/{args_cli.rounds}: reached {reached.float().mean():.3f}  fell {fell.float().mean():.3f}")

    R = {k: np.concatenate(v) for k, v in rec.items()}
    intended = np.minimum(R["v_cmd"] * u.max_episode_length_s, goal)
    R["crossed"] = np.clip(R["dist"] / np.maximum(intended, 1e-6), 0.0, 1.0)
    floor = np.array([CORRIDOR_TERRAIN_NAMES[v].split("_", 1)[1] for v in R["variant"]])

    def row(mask):
        return 100 * R["crossed"][mask].mean(), 100 * R["reached"][mask].mean(), 100 * R["fell"][mask].mean(), int(mask.sum())

    print(f"\n{'variant':<26}{'crossed %':>10}{'reached %':>10}{'fell %':>8}{'n':>6}")
    for i, name in CORRIDOR_TERRAIN_NAMES.items():
        print(f"{name:<26}" + "{:>10.1f}{:>10.1f}{:>8.1f}{:>6}".format(*row(R["variant"] == i)))
    print("-" * 60)
    summary = {}
    for cat in ("sparse", "stepped", "continuous"):
        mask = np.isin(floor, [f for f in CORRIDOR_FLOORS if CORRIDOR_FLOOR_CATEGORY[f] == cat])
        summary[cat] = row(mask)
        print(f"{'[' + cat + ']':<26}" + "{:>10.1f}{:>10.1f}{:>8.1f}{:>6}".format(*summary[cat]))
    summary["all"] = row(np.ones_like(floor, dtype=bool))
    print(f"{'[all]':<26}" + "{:>10.1f}{:>10.1f}{:>8.1f}{:>6}".format(*summary["all"]))

    if args_cli.save_results:
        path = args_cli.output or Path(run_dir) / "corridor_validation.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"records": R, "summary": summary, "terrain_names": CORRIDOR_TERRAIN_NAMES,
                    "teacher_checkpoint": str(Path(args_cli.checkpoint).resolve()),
                    "student_checkpoint": str(args_cli.closed_loop_student.resolve())
                    if args_cli.closed_loop_student else None,
                    "student_mode": args_cli.closed_loop_mode,
                    "depth_occlusion_percent": args_cli.depth_occlusion
                    if args_cli.closed_loop_student else None}, path)
        print(f"[INFO] saved {path}")
    env.close()


if __name__ == "__main__":
    main()
