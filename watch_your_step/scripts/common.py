import os
from inspect import signature

import gymnasium as gym
import torch
import yaml
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

import fpm  # noqa: F401
from fpm.foot_pred import latest_foot_model
from fpm.vecenv import FiniteRslRlVecEnvWrapper


def make_env_and_policy(task: str, env_cfg, agent_cfg, checkpoint: str, device: str | None = None, *, render_mode=None, elev_checkpoint=None, elev_vision=False, fpm_source=None, distillation=False, gated_fpm=False, wys_patches=False, full_height=False, visual_frames=1, student_mode="gated", bev_checkpoint=None, closed_loop_mode=None):
    run_dir = os.path.dirname(os.path.abspath(checkpoint))
    env_cfg.log_dir = run_dir
    env_cfg.load_run_dir = fpm_source or run_dir
    if device is not None:
        env_cfg.sim.device = device
        agent_cfg.device = device
    params_path = os.path.join(run_dir, "params", "agent.yaml")
    if os.path.isfile(params_path):
        with open(params_path) as stream:
            saved_agent = yaml.safe_load(stream)
        policy_class = saved_agent.get("policy", {}).get("class_name")
        if policy_class in (
            "fpm.local_map_policy:LocalMapActorCritic",
            "fpm.local_map_policy:VisualLocalMapActorCritic",
            "fpm.local_map_policy:WideVisualLocalMapActorCritic",
        ):
            from fpm.local_map_policy import configure_local_map_policy

            configure_local_map_policy(
                env_cfg, agent_cfg,
                vision=not policy_class.endswith(":LocalMapActorCritic"),
                wide_map=policy_class.endswith(":WideVisualLocalMapActorCritic"),
            )
        if policy_class == "fpm.foothold_policy:GatedFootholdActorCritic":
            from fpm.foothold_policy import configure_foothold_policy

            configure_foothold_policy(env_cfg, agent_cfg)
    print(f"[INFO] policy {checkpoint}\n[INFO] FPM {latest_foot_model(run_dir)}")
    wrapper = FiniteRslRlVecEnvWrapper
    options = {}
    if elev_checkpoint or gated_fpm or bev_checkpoint or closed_loop_mode:
        from fpm.elev_policy import ElevPolicyEnv
        from jepa_elevation.hiking_camera import camera_cfg

        env_cfg.scene.depth_camera = camera_cfg()
        env_cfg.observations.policy.foothold_scan.noise = None
        env_cfg.observations.policy.foothold_scan.params.update(xy_drift_range=(0., 0.), z_drift_range=(0., 0.))
        for group in (env_cfg.observations.policy, env_cfg.observations.critic):
            group.foothold_scan.params.update(train_fpm=False, force_model=True)
        agent_cfg.algorithm.symmetry_cfg = None
        wrapper = ElevPolicyEnv
        options = dict(checkpoint=elev_checkpoint, vision=elev_vision, distillation=distillation,
                       gated_fpm=gated_fpm, wys_patches=wys_patches, full_height=full_height,
                       visual_frames=visual_frames, student_mode=student_mode,
                       bev_checkpoint=bev_checkpoint, closed_loop_mode=closed_loop_mode)
    env = wrapper(gym.make(task, cfg=env_cfg, render_mode=render_mode), clip_actions=agent_cfg.clip_actions, **options)
    train_cfg = agent_cfg.to_dict()
    if elev_vision:
        train_cfg["obs_groups"]["policy"] = ["policy", "depth_features"]
    ppo_args = set(signature(PPO.__init__).parameters)
    train_cfg["algorithm"] = {
        key: value
        for key, value in train_cfg["algorithm"].items()
        if key == "class_name" or key in ppo_args
    }
    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint, load_optimizer=False, map_location=env.unwrapped.device)
    return env, runner.get_inference_policy(device=env.unwrapped.device), run_dir


def terrain_column(env) -> torch.Tensor:
    u = env.unwrapped
    centers = u.scene.terrain.terrain_origins.mean(dim=0)[:, :2].to(u.device)
    return torch.cdist(u.scene["robot"].data.root_pos_w[:, :2], centers).argmin(dim=-1)
