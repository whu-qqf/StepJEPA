from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def stand_still_nominal_pose(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) < threshold) & (cmd[:, 2].abs() < threshold)
    error = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.exp(-error / std) * standing.float()


def track_lin_vel_xy_fine_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Narrow-window planar velocity tracking used only by the F probe."""
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(command[:, :2], dim=1) >= 0.10
    error = torch.linalg.norm(env.scene["robot"].data.root_lin_vel_b[:, :2] - command[:, :2], dim=1)
    return torch.exp(-torch.square(error / std)) * moving.float()


def straight_heading_drift_2s_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    dpsi, _, valid = env.command_manager.get_term(command_name).straight_drift_terms(env)
    return torch.exp(-torch.square(dpsi / std)) * valid.float()


def straight_lateral_drift_2s_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    _, dy, valid = env.command_manager.get_term(command_name).straight_drift_terms(env)
    return torch.exp(-torch.square(dy / std)) * valid.float()


def straight_ang_vel_z_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    straight = (command[:, 0] >= 0.10) & (command[:, 1] == 0.0) & (command[:, 2] == 0.0)
    wz = env.scene["robot"].data.root_ang_vel_b[:, 2]
    return torch.exp(-torch.square(wz / std)) * straight.float()


def action_rate_l2_bounded(env: ManagerBasedRLEnv, max_delta: float = 5.0) -> torch.Tensor:
    delta = env.action_manager.action - env.action_manager.prev_action
    delta = torch.nan_to_num(delta, nan=max_delta, posinf=max_delta, neginf=-max_delta).clamp(-max_delta, max_delta)
    return torch.sum(torch.square(delta), dim=1)


def upright_posture(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.72,
    std: float = 0.06,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    lowest_foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2].min(dim=1).values
    deficit = (target_height - (asset.data.root_pos_w[:, 2] - lowest_foot_z)).clamp(min=0.0)
    return torch.exp(-torch.square(deficit) / std**2)

def dof_pos_limits(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    limits = asset.data.soft_joint_pos_limits
    q = asset.data.joint_pos
    out = (limits[..., 0] - q).clamp_min(0.0) + (q - limits[..., 1]).clamp_min(0.0)
    return torch.sum(out, dim=1)


def action_target_pos_limits(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    scale = float(env.cfg.actions.joint_pos.scale)
    q_raw = asset.data.default_joint_pos + scale * env.action_manager.action
    limits = asset.data.soft_joint_pos_limits
    out = (limits[..., 0] - q_raw).clamp_min(0.0) + (q_raw - limits[..., 1]).clamp_min(0.0)
    return torch.sum(torch.square(out), dim=1)


def joint_speed_limit_penalty(env: ManagerBasedRLEnv, soft_limits=(9.0, 9.0, 8.5, 8.5, 8.5, 8.5)) -> torch.Tensor:
    """Mean four-substep squared excess over the six knee/ankle soft limits."""
    term = env.action_manager.get_term("joint_pos")
    dq = term.reward_substeps().abs()
    limits = dq.new_tensor(soft_limits).view(1, 1, 6)
    # Sum over the six monitored joints for each 200 Hz substep, then average
    # the four substeps belonging to the 50 Hz policy action.
    excess = torch.relu(dq - limits).square()
    return excess.reshape(-1, 4, 3, 2).sum(-1).sum(-1).mean(-1)


def action_acc_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Second difference of the raw request action, reset-safe and optional."""
    term = env.action_manager.get_term("joint_pos")
    previous = term.previous_requested_action
    previous_previous = term.previous_previous_requested_action
    current = term.raw_actions
    return (current - 2 * previous + previous_previous).square().mean(dim=1)
