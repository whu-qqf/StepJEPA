"""Co-train the locomotion policy (PPO) and the foothold prediction model."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-G1-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--run_name", type=str, default=None)
parser.add_argument(
    "--logger",
    type=str,
    default=None,
    choices=["tensorboard", "wandb", "neptune", "swanlab"],
)
parser.add_argument("--resume", type=str, default=None, help="Checkpoint (model_*.pt) to resume; its FPM is reused.")
parser.add_argument("--stairs-slopes", action="store_true", help="Train on stairs and slopes only.")
parser.add_argument("--height-noise", type=float, default=0.0, help="Maximum truncated Gaussian local-map noise in metres (0 to 0.05).")
parser.add_argument("--local-map", action="store_true", help="Train the ground-truth local elevation policy.")
parser.add_argument("--local-map-vision", action="store_true", help="Train a depth CNN together with local-map PPO.")
parser.add_argument("--gated-footholds", action="store_true")
parser.add_argument("--wide-map", action="store_true", help="Use 128 local-map features with the visual actor.")
parser.add_argument("--elev_checkpoint")
parser.add_argument("--elev_vision", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if not 0.0 <= args_cli.height_noise <= 0.05 or (args_cli.height_noise and not args_cli.local_map):
    parser.error("--height-noise requires --local-map and a value between 0 and 0.05 metres")
if args_cli.gated_footholds and (not args_cli.local_map_vision or args_cli.wide_map):
    parser.error("--gated-footholds requires --local-map-vision with the standard map width")
if args_cli.wide_map and not args_cli.local_map_vision:
    parser.error("--wide-map requires --local-map-vision")
if args_cli.local_map_vision and not (args_cli.local_map and args_cli.enable_cameras):
    parser.error("--local-map-vision requires --local-map and --enable_cameras")
if args_cli.local_map and (args_cli.elev_checkpoint or args_cli.elev_vision):
    parser.error("--local-map uses ground-truth maps and cannot be combined with camera policy options")
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import os
from datetime import datetime
from inspect import signature

import gymnasium as gym
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils.hydra import hydra_task_config

import fpm  # noqa: F401
from fpm.vecenv import FiniteRslRlVecEnvWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    if args_cli.local_map:
        from fpm.local_map_policy import configure_local_map_policy

        configure_local_map_policy(
            env_cfg, agent_cfg, height_noise=args_cli.height_noise,
            vision=args_cli.local_map_vision, wide_map=args_cli.wide_map
        )
        if args_cli.gated_footholds:
            from fpm.foothold_policy import configure_foothold_policy

            configure_foothold_policy(env_cfg, agent_cfg, height_noise=args_cli.height_noise, training=True)
        agent_cfg.experiment_name = "g1_local_map"
        agent_cfg.save_interval = 100

    if args_cli.local_map and not args_cli.stairs_slopes:
        from copy import deepcopy

        generator = deepcopy(env_cfg.scene.terrain.terrain_generator)
        keys = ("pyramid_stairs", "pyramid_stairs_inv", "hf_pyramid_slope", "hf_pyramid_slope_inv", "pit")
        generator.sub_terrains = {key: generator.sub_terrains[key] for key in keys}
        # Preserve the selected WYS weights at one column per 0.025 weight.
        generator.num_cols = round(sum(cfg.proportion for cfg in generator.sub_terrains.values()) / 0.025)
        env_cfg.scene.terrain.terrain_generator = generator

    if args_cli.stairs_slopes:
        from copy import deepcopy

        generator = deepcopy(env_cfg.scene.terrain.terrain_generator)
        keys = ("pyramid_stairs", "pyramid_stairs_inv", "hf_pyramid_slope", "hf_pyramid_slope_inv")
        generator.sub_terrains = {key: generator.sub_terrains[key] for key in keys}
        for terrain in generator.sub_terrains.values():
            terrain.proportion = 1 / len(keys)
        env_cfg.scene.terrain.terrain_generator = generator

    run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, run))
    os.makedirs(log_dir, exist_ok=True)
    env_cfg.log_dir = log_dir
    if args_cli.resume:
        env_cfg.load_run_dir = os.path.dirname(os.path.abspath(args_cli.resume))
    print(f"[INFO] Logging to {log_dir}")

    wrapper = FiniteRslRlVecEnvWrapper
    wrapper_options = {}
    if args_cli.elev_checkpoint:
        from fpm.elev_policy import ElevPolicyEnv, initialize_policy
        from jepa_elevation.hiking_camera import camera_cfg

        env_cfg.scene.depth_camera = camera_cfg()
        for group in (env_cfg.observations.policy, env_cfg.observations.critic):
            group.foothold_scan.params.update(train_fpm=False, force_model=True)
        env_cfg.observations.policy.foothold_scan.params.update(xy_drift_range=(0., 0.), z_drift_range=(0., 0.))
        env_cfg.observations.policy.foothold_scan.noise = None
        agent_cfg.algorithm.symmetry_cfg = None
        agent_cfg.algorithm.learning_rate = 3e-4
        agent_cfg.save_interval = 100
        wrapper = ElevPolicyEnv
        wrapper_options = dict(checkpoint=args_cli.elev_checkpoint, vision=args_cli.elev_vision)
    env = wrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions, **wrapper_options)
    if args_cli.local_map_vision:
        manager = env.unwrapped.observation_manager
        terms = manager.active_terms["policy"]
        dimensions = manager.group_obs_term_dim["policy"]
        from fpm.local_map_policy import DEPTH_CELLS, MAP_CELLS

        if (terms[0], dimensions[0], terms[-1], dimensions[-1]) != (
            "depth_image", (DEPTH_CELLS,), "foothold_scan", (MAP_CELLS,)
        ):
            raise RuntimeError(f"Unexpected visual policy observation layout: {list(zip(terms, dimensions))}")
        print("Verified policy observation order: depth, proprioception and commands, local elevation.", flush=True)
    train_cfg = agent_cfg.to_dict()
    if args_cli.elev_vision:
        train_cfg["obs_groups"]["policy"] = ["policy", "depth_features"]
    # Isaac Lab 2.3.2 exposes fields added in newer rsl-rl releases, while
    # this repository pins rsl-rl 3.3.0. Keep only arguments accepted by the
    # algorithm implemented by the pinned package.
    ppo_args = set(signature(PPO.__init__).parameters)
    train_cfg["algorithm"] = {
        key: value
        for key, value in train_cfg["algorithm"].items()
        if key == "class_name" or key in ppo_args
    }
    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume:
        if args_cli.elev_checkpoint:
            initialize_policy(runner.alg.policy, args_cli.resume)
        else:
            runner.load(args_cli.resume)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    if args_cli.elev_checkpoint:
        dump_yaml(os.path.join(log_dir, "params", "elev_policy.yaml"), {
            "reconstruction_checkpoint": os.path.abspath(args_cli.elev_checkpoint),
            "initial_policy_checkpoint": os.path.abspath(args_cli.resume) if args_cli.resume else None,
            "vision": args_cli.elev_vision,
        })
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=not args_cli.elev_checkpoint)
    env.close()


if __name__ == "__main__":
    main()
    # Isaac Lab 2.3.2 can segfault in Kit's native shutdown path after the
    # benchmark's 2.3.0 environment closes. Training artifacts are already
    # flushed at this point, so let the process terminate without that call.
