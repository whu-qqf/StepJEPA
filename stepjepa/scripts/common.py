import os
from inspect import signature

import gymnasium as gym
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

import fpm  # noqa: F401
from fpm.foot_pred import latest_foot_model
from fpm.vecenv import FiniteRslRlVecEnvWrapper


def make_env_and_policy(
    task: str, env_cfg, agent_cfg, checkpoint: str, device: str | None = None, *,
    render_mode=None, bev_checkpoint=None, closed_loop_mode=None,
    actor_state_noise=False, wys_observation_noise=False, wys_actor_encoding=False,
    action_delay_steps=0, camera_jitter=False, equivariant_fpm=False,
    substep_action_delay=False, action_delay_profile="orin_v1", action_delay_jitter=.10,
    action_delay_max_ms=30.0, joint_speed_penalty=False,
    action_acc_l2_weight=0.0, deployment_actuator_emulation=False, field_profile="",
    field_position=True, field_rate=True, field_envelope=False, field_effort=True,
):
    run_dir = os.path.dirname(os.path.abspath(checkpoint))
    env_cfg.log_dir = run_dir
    env_cfg.load_run_dir = run_dir
    instrument_substeps = deployment_actuator_emulation or substep_action_delay or joint_speed_penalty or action_acc_l2_weight != 0
    if instrument_substeps:
        if action_delay_steps:
            raise ValueError("substep action delay cannot be combined with action_delay_steps")
        from dataclasses import fields
        from copy import deepcopy
        from fpm.mdp import DelayedJointPositionActionCfg
        original = env_cfg.actions.joint_pos
        values = {field.name: deepcopy(getattr(original, field.name))
                  for field in fields(original) if field.name != "class_type"}
        env_cfg.actions.joint_pos = DelayedJointPositionActionCfg(
            **values, substep_action_delay=substep_action_delay,
            action_delay_profile=action_delay_profile, action_delay_jitter=action_delay_jitter,
            action_delay_max_ms=action_delay_max_ms,
            deployment_actuator_emulation=deployment_actuator_emulation, field_profile=field_profile,
            field_position=field_position, field_rate=field_rate, field_envelope=field_envelope,
            field_effort=field_effort,
        )
    if device is not None:
        env_cfg.sim.device = device
        agent_cfg.device = device
    print(f"[INFO] policy {checkpoint}\n[INFO] FPM {latest_foot_model(run_dir)}")
    wrapper = FiniteRslRlVecEnvWrapper
    options = {}
    if bev_checkpoint or closed_loop_mode:
        from fpm.elev_policy import ElevPolicyEnv
        from fpm.hiking_camera import camera_cfg

        env_cfg.scene.depth_camera = camera_cfg()
        env_cfg.observations.policy.foothold_scan.params.update(train_fpm=False, force_model=True)
        env_cfg.observations.policy.foothold_scan.noise = None
        env_cfg.observations.policy.foothold_scan.params.update(xy_drift_range=(0., 0.), z_drift_range=(0., 0.))
        for group in (env_cfg.observations.policy, env_cfg.observations.critic):
            group.foothold_scan.params.update(train_fpm=False, force_model=True)
        agent_cfg.algorithm.symmetry_cfg = None
        wrapper = ElevPolicyEnv
        options = dict(
            bev_checkpoint=bev_checkpoint, closed_loop_mode=closed_loop_mode,
            actor_state_noise=actor_state_noise, wys_observation_noise=wys_observation_noise,
            wys_actor_encoding=wys_actor_encoding,
            action_delay_steps=action_delay_steps,
            camera_jitter=camera_jitter, equivariant_fpm=equivariant_fpm,
        )
    env = wrapper(gym.make(task, cfg=env_cfg, render_mode=render_mode), clip_actions=agent_cfg.clip_actions, **options)
    if instrument_substeps:
        from fpm.substep_diagnostics import SubstepDiagnostics
        env.substep_diagnostics = SubstepDiagnostics(env.unwrapped)
        env.substep_diagnostics.attach()
    train_cfg = agent_cfg.to_dict()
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
