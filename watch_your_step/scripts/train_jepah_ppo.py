"""Fine-tune the distilled local-patch JEPA-H student on waypoint traversal."""
import argparse
from copy import deepcopy
from inspect import signature
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--distilled", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument("--num-envs", type=int, default=480)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
from isaaclab.managers import RewardTermCfg
from isaaclab_tasks.utils import load_cfg_from_registry
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

from common import make_env_and_policy
from fpm.foothold_policy import WYSPatchStudent
from fpm.terrains import TRAINING_TERRAINS_CFG
from fpm.terrains.hf_terrains import platform_course
import traversal


def progress_toward_goal(env):
    robot = env.scene["robot"].data
    target = env.command_manager.get_term("base_velocity").target_xy
    delta = target - robot.root_pos_w[:, :2]
    direction = delta / delta.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return (robot.root_lin_vel_w[:, :2] * direction).sum(dim=1).clamp(-1.0, 1.0)


def arrived(env):
    return env.termination_manager.get_term("route_goal") & ~fell(env)


def fell(env):
    manager = env.termination_manager
    return manager.get_term("bad_orientation") | manager.get_term("nan_state")


def main():
    source = json.loads((args.distilled / "config.json").read_text())
    assert not source["full_height"]
    keys = source["terrains"]
    task = "FPM-G1-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    cfg.seed = 711
    cfg.scene.num_envs = args.num_envs
    cfg.curriculum.terrain_levels = None
    generator = deepcopy(cfg.scene.terrain.terrain_generator)
    generator.sub_terrains = {key: generator.sub_terrains[key] for key in keys[:-1]}
    stones = deepcopy(TRAINING_TERRAINS_CFG.sub_terrains["stepping_stones"])
    stones.function = platform_course
    stones.platform_width = 0.0
    generator.sub_terrains[keys[-1]] = stones
    generator.num_cols = len(keys)
    for terrain in generator.sub_terrains.values():
        terrain.proportion = 1 / len(keys)
    cfg.scene.terrain.terrain_generator = generator
    traversal.STARTS = (*traversal.STARTS[:5], -2.90)
    traversal.GOALS = (*traversal.GOALS[:5], 2.90)
    traversal.configure_traversal(cfg)
    generator.horizontal_scale = 0.05
    generator.seed = cfg.seed

    cfg.rewards.waypoint_progress = RewardTermCfg(func=progress_toward_goal, weight=2.0)
    cfg.rewards.waypoint_arrival = RewardTermCfg(func=arrived, weight=2.0 / 0.02)
    cfg.rewards.termination_penalty = RewardTermCfg(func=fell, weight=-2.0 / 0.02)
    iteration = source["iterations"]
    reconstruction = args.distilled / f"reconstructor_{iteration}.pt"
    checkpoint = args.distilled / f"student_{iteration}.pt"
    env, _, _ = make_env_and_policy(
        task, cfg, agent, source["teacher"], args.device,
        elev_checkpoint=str(reconstruction), distillation=True, gated_fpm=True, wys_patches=True,
    )
    try:
        env.fixed_episode_occlusion = True
        env.reconstruction.model.eval()
        raw = env.unwrapped
        terrain = raw.scene.terrain
        proportions = torch.tensor([.075, .075, .075, .075, .20, .50], device=env.device)
        quantiles = (torch.arange(env.num_envs, device=env.device) + .5) / env.num_envs
        columns = torch.searchsorted(proportions.cumsum(0), quantiles)
        levels = torch.randint(0, 4, (env.num_envs,), device=env.device)
        terrain.terrain_types.copy_(columns)
        terrain.terrain_levels.copy_(levels)
        terrain.env_origins.copy_(terrain.terrain_origins[levels, columns])
        obs, _ = env.reset()

        settings = agent.to_dict()
        settings["obs_groups"] = {"policy": ["student"], "critic": ["critic"]}
        settings["policy"].update(
            class_name="fpm.foothold_policy:WYSPatchStudent", actor_hidden_dims=[512, 256, 128],
            init_noise_std=.05, actor_obs_normalization=False,
        )
        ppo_args = signature(PPO.__init__).parameters
        settings["algorithm"] = {
            key: value for key, value in settings["algorithm"].items()
            if key == "class_name" or key in ppo_args
        }
        settings["algorithm"].update(learning_rate=3e-5, schedule="fixed", entropy_coef=0.0)
        settings.update(save_interval=50, logger="tensorboard")
        args.output.mkdir(parents=True, exist_ok=False)
        runner = OnPolicyRunner(env, settings, log_dir=str(args.output), device=env.device)
        distilled = WYSPatchStudent(
            obs, {"policy": ["student"], "critic": ["critic"]}, env.num_actions,
            actor_hidden_dims=[512, 256, 128],
        ).to(env.device)
        distilled.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        policy = runner.alg.policy
        actor_prefixes = ("actor.", "depth_encoder.", "gate.")
        actor_weights = {key: value for key, value in distilled.state_dict().items()
                         if key.startswith(actor_prefixes)}
        assert actor_weights.keys() == {key for key in policy.state_dict() if key.startswith(actor_prefixes)}
        policy.load_state_dict(actor_weights, strict=False)
        with torch.no_grad():
            torch.testing.assert_close(policy.act_inference(obs), distilled.act_inference(obs), rtol=0, atol=0)
        print("Verified exact deterministic action match before PPO", flush=True)
        metadata = {
            "student": str(checkpoint), "reconstructor": str(reconstruction), "teacher_fpm_source": source["teacher"],
            "seed": cfg.seed, "terrain_slots": dict(zip(keys, torch.bincount(columns).tolist())),
            "iterations": args.iterations, "learning_rate": 3e-5, "initial_action_std": .05,
            "occlusion_probability": .5, "horizontal_scale_m": generator.horizontal_scale,
        }
        (args.output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        runner.learn(num_learning_iterations=args.iterations)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
