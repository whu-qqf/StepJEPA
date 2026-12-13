"""Command-tracking success and fall rate on the training and unseen terrains."""

import argparse
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-G1-Validate-Locomotion-v0")
policy_args = parser.add_mutually_exclusive_group(required=True)
policy_args.add_argument("--checkpoint", type=str)
policy_args.add_argument("--hiking-onnx", type=str, help="Hiking deployment directory containing params and exported models.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--num_steps", type=int, default=1100)
parser.add_argument("--save_results", action="store_true")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--reset_xy_range", type=float, default=None,
                    help="Diagnostic only: override reset XY half-range; default preserves the benchmark.")
parser.add_argument("--challenge-terrains", action="store_true")
parser.add_argument("--traversal-output", type=str)
parser.add_argument("--dreamer-map", type=Path, help="Replace the elevation readout while retaining the existing actor and direct depth encoder.")
parser.add_argument("--single-gap", action="store_true")
parser.add_argument("--sparse-platform-course", action="store_true")
parser.add_argument("--closed-loop-student", type=Path)
parser.add_argument("--closed-loop-mode", choices=("elev_support", "elev_only", "depth8_only"))
parser.add_argument("--bev-checkpoint", type=Path,
                    help="Frozen BEV-SRU checkpoint required for elevation-based closed-loop students.")
parser.add_argument("--depth-occlusion", type=int, choices=(0, 50), default=0)
parser.add_argument("--validation-output", type=Path)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if (args_cli.single_gap or args_cli.traversal_output) and not args_cli.challenge_terrains:
    parser.error("--single-gap and --traversal-output require --challenge-terrains")
if args_cli.sparse_platform_course and not args_cli.traversal_output:
    parser.error("--sparse-platform-course requires --traversal-output")
if args_cli.single_gap and args_cli.traversal_output:
    parser.error("Fixed traversal uses the WYS pit route with two crossings")
if bool(args_cli.closed_loop_student) != bool(args_cli.closed_loop_mode):
    parser.error("--closed-loop-student and --closed-loop-mode must be supplied together")
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import json
import os
from copy import deepcopy

import yaml
from collections import Counter

import torch
from common import make_env_and_policy, terrain_column

from isaaclab_tasks.utils.hydra import hydra_task_config

from fpm.terrains import LOCOMOTION_TERRAIN_CATEGORY, LOCOMOTION_TERRAIN_NAMES, SPARSE_TERRAINS

STANDSTILL_THRESH = 0.1
MIN_FALL_TIME_S = 3.0


def _summary(acc, fell, names):
    a = [x for i in names for x in acc[i]]
    f = [x for i in names for x in fell[i]]
    return (100 * sum(a) / len(a), 100 * sum(f) / len(f), len(a)) if a else (float("nan"), float("nan"), 0)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args_cli.reset_xy_range is not None:
        if args_cli.reset_xy_range < 0:
            raise ValueError("--reset_xy_range must be nonnegative")
        for axis in ("x", "y"):
            env_cfg.events.reset_base.params["pose_range"][axis] = (-args_cli.reset_xy_range, args_cli.reset_xy_range)
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        agent_cfg.seed = args_cli.seed
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    terrain_names = LOCOMOTION_TERRAIN_NAMES
    categories = LOCOMOTION_TERRAIN_CATEGORY
    if args_cli.challenge_terrains:
        from fpm.terrains import TRAINING_TERRAINS_CFG

        generator = deepcopy(env_cfg.scene.terrain.terrain_generator)
        keys = ("pyramid_stairs", "pyramid_stairs_inv", "hf_pyramid_slope", "hf_pyramid_slope_inv", "pit")
        if args_cli.traversal_output:
            keys += ("stepping_stones",)
        available = generator.sub_terrains
        generator.sub_terrains = {key: deepcopy(available[key] if key in available else TRAINING_TERRAINS_CFG.sub_terrains[key]) for key in keys}
        generator.sub_terrains["pit"].single_trench = args_cli.single_gap
        generator.num_cols = len(keys)
        for terrain_cfg in generator.sub_terrains.values():
            terrain_cfg.proportion = 1 / len(keys)
        env_cfg.scene.terrain.terrain_generator = generator
        terrain_names = dict(enumerate(keys))
        categories = {key: "challenge" for key in keys}

    if args_cli.traversal_output:
        from traversal import configure_traversal, evaluate_traversal
        if args_cli.sparse_platform_course:
            import traversal
            from fpm.terrains import TRAINING_TERRAINS_CFG
            from fpm.terrains.hf_terrains import platform_course

            generator = env_cfg.scene.terrain.terrain_generator
            tile = deepcopy(TRAINING_TERRAINS_CFG.sub_terrains["stepping_stones"])
            tile.function = platform_course
            tile.platform_width = 0.0
            tile.proportion = 1.0
            generator.sub_terrains = {"sparse_footholds": tile}
            generator.num_cols = 1
            generator.horizontal_scale = 0.05
            terrain_names = {0: "sparse_footholds"}
            traversal.STARTS = (-2.90,)
            traversal.GOALS = (2.90,)

        configure_traversal(env_cfg)
        if args_cli.sparse_platform_course:
            generator.difficulty_range = (0.0, 0.65)

    if args_cli.hiking_onnx:
        from hiking_onnx import make_hiking_policy

        env, policy, run_dir = make_hiking_policy(args_cli.task, env_cfg, args_cli.hiking_onnx, args_cli.device)
    elif args_cli.closed_loop_student:
        from fpm.guidewalk_policy import load_guidewalk_student

        mode = args_cli.closed_loop_mode
        if mode != "depth8_only" and args_cli.bev_checkpoint is None:
            parser.error("--bev-checkpoint is required for elevation-based closed-loop students")
        bev_checkpoint = str(args_cli.bev_checkpoint) if args_cli.bev_checkpoint else None
        env, _, run_dir = make_env_and_policy(
            args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device,
            bev_checkpoint=bev_checkpoint, closed_loop_mode=mode,
        )
        env.evaluation_occlusion = args_cli.depth_occlusion
        env.cached = None
        obs, _ = env.reset()
        student = load_guidewalk_student(mode, args_cli.closed_loop_student, obs,
                                         env.num_actions, env.device)
        policy = student.act_inference
        run_dir = str(args_cli.validation_output.parent if args_cli.validation_output else args_cli.closed_loop_student.parent)
    else:
        options = {}
        metadata = Path(args_cli.checkpoint).resolve().parent / "params/elev_policy.yaml"
        if metadata.is_file():
            config = yaml.safe_load(metadata.read_text())
            options = dict(elev_checkpoint=config["reconstruction_checkpoint"], elev_vision=config["vision"],
                           fpm_source=str(Path(config["initial_policy_checkpoint"]).parent))
        env, policy, run_dir = make_env_and_policy(args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device, **options)
    if args_cli.dreamer_map:
        from jepa_elevation.dreamer_model import DreamerHeightModel

        dreamer = DreamerHeightModel(device=str(env.device)).to(env.device).eval()
        checkpoint = torch.load(args_cli.dreamer_map, map_location=env.device, weights_only=True)
        dreamer.load_state_dict(checkpoint["model"])
        def replace_height(module, inputs, output):
            depth, state = inputs[:2]
            return {**output, "height": dreamer.reconstruct(depth, state)[..., -23:]}
        env.reconstruction.model.register_forward_hook(replace_height)
        env.cached = None

    if args_cli.traversal_output:
        evaluate_traversal(env, policy, terrain_names, args_cli.traversal_output)
        env.close()
        return
    u = env.unwrapped
    n, dt, ep_len = u.num_envs, u.step_dt, u.max_episode_length_s

    obs = env.get_observations()
    terrain = terrain_column(env).cpu()
    cmd = u.command_manager.get_command("base_velocity")[:, :2].clone()
    dist = torch.zeros(n, device=u.device)
    time = torch.zeros(n, device=u.device)
    acc = {t: [] for t in terrain_names}
    fell = {t: [] for t in terrain_names}
    raw = {t: Counter() for t in terrain_names}
    episodes_seen = [0] * n
    terminated_time = 0.0

    for step in range(args_cli.num_steps):
        vel_b = u.scene["robot"].data.root_lin_vel_b[:, :2]
        cmd_mag = torch.norm(cmd, dim=-1)
        dist += (vel_b * cmd / cmd_mag.unsqueeze(-1).clamp(min=1e-6)).sum(dim=-1) * dt
        time += dt

        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))

        done = dones.bool()
        for i in done.nonzero(as_tuple=False).squeeze(-1).tolist():
            t_ep, mag = time[i].item(), cmd_mag[i].item()
            is_fall = t_ep < ep_len - 2 * dt
            counts = raw[int(terrain[i])]
            counts["completed_episodes"] += 1
            counts["falls"] += int(is_fall)
            counts["timeouts"] += int(not is_fall)
            counts["standstill_excluded"] += int(mag < STANDSTILL_THRESH)
            counts["early_fall_excluded"] += int(is_fall and t_ep < MIN_FALL_TIME_S)
            phase = "initial" if episodes_seen[i] == 0 else "subsequent"
            counts[f"{phase}_episodes"] += 1
            counts[f"{phase}_falls"] += int(is_fall)
            counts[f"{phase}_early_falls"] += int(is_fall and t_ep < MIN_FALL_TIME_S)
            episodes_seen[i] += 1
            terminated_time += t_ep
            if mag < STANDSTILL_THRESH or (is_fall and t_ep < MIN_FALL_TIME_S):
                continue
            acc[int(terrain[i])].append(min(1.0, max(0.0, dist[i].item() / (mag * ep_len))))
            fell[int(terrain[i])].append(is_fall)
        dist[done] = 0.0
        time[done] = 0.0
        cmd[done] = u.command_manager.get_command("base_velocity")[done, :2]
        if (step + 1) % 100 == 0:
            print(f"[INFO] step {step + 1}/{args_cli.num_steps}  episodes {sum(len(v) for v in acc.values())}")

    print(f"\n{'terrain':<24}{'cat':<7}{'success %':>10}{'falls %':>9}{'n':>7}")
    for t, name in terrain_names.items():
        s, f, k = _summary(acc, fell, [t])
        print(f"{name:<24}{categories[name]:<7}{s:>10.1f}{f:>9.1f}{k:>7}")
    groups = {"challenge": list(terrain_names)} if args_cli.challenge_terrains else {
        "train": [t for t, nm in terrain_names.items() if categories[nm] == "train"],
        "ood": [t for t, nm in terrain_names.items() if categories[nm] == "ood"],
        "sparse": [t for t, nm in terrain_names.items() if nm in SPARSE_TERRAINS],
        "all": list(terrain_names),
    }
    print("-" * 57)
    for label, ids in groups.items():
        s, f, k = _summary(acc, fell, ids)
        print(f"{'[' + label + ']':<31}{s:>10.1f}{f:>9.1f}{k:>7}")

    if args_cli.save_results:
        stem = "challenge_validation" if args_cli.challenge_terrains else "locomotion_validation"
        if args_cli.single_gap:
            stem += "_single_gap"
        path = (args_cli.validation_output if args_cli.validation_output else Path(run_dir) / (stem + ".pt"))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"success": acc, "fell": fell, "terrain_names": terrain_names}, path)
        print(f"[INFO] saved {path}")
        from fpm.mdp import current_foot_model_path

        def nullable(value):
            return value if value == value else None

        def group_result(ids):
            score, falls, count = _summary(acc, fell, ids)
            counts = sum((raw[i] for i in ids), Counter())
            total = counts["completed_episodes"]
            return {
                "official_completion_percent": nullable(score),
                "official_fall_percent": nullable(falls),
                "official_episode_count": count,
                "raw_counts": dict(counts),
                "raw_fall_percent": 100.0 * counts["falls"] / total if total else None,
            }

        report = {
            "checkpoint": os.path.realpath(args_cli.checkpoint or args_cli.hiking_onnx),
            "student_checkpoint": str(args_cli.closed_loop_student.resolve()) if args_cli.closed_loop_student else None,
            "student_mode": args_cli.closed_loop_mode,
            "depth_occlusion_percent": args_cli.depth_occlusion if args_cli.closed_loop_student else None,
            "fpm": os.path.realpath(current_foot_model_path()) if current_foot_model_path() else None,
            "seed": env_cfg.seed,
            "single_gap": args_cli.single_gap,
            "evaluation_variant": "default_reset" if args_cli.reset_xy_range is None else "restricted_reset_diagnostic",
            "reset_xy_half_range_m": args_cli.reset_xy_range,
            "num_envs": n,
            "num_steps": args_cli.num_steps,
            "step_dt": dt,
            "episode_duration_s": ep_len,
            "unfinished_episodes_at_end": int((time > 0).sum().item()),
            "observed_robot_seconds": n * dt * args_cli.num_steps,
            "terminated_episode_seconds": terminated_time,
            "groups": {label: group_result(ids) for label, ids in groups.items()},
            "terrains": {name: group_result([t]) for t, name in terrain_names.items()},
            "metric_note": "Official success is clipped distance completion, not binary traversal success. "
            "Official scoring excludes standstill commands and falls before 3 s. Raw counts include both. "
            "Exclusion counts can overlap. Fall/timeout classification uses the original duration heuristic. "
            "Unfinished episodes are not scored; short rollouts can censor surviving episodes.",
        }
        path = (args_cli.validation_output.with_suffix(".json") if args_cli.validation_output
                else Path(run_dir) / (stem + ".json"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(f"[INFO] saved {path}")
    env.close()


if __name__ == "__main__":
    main()
