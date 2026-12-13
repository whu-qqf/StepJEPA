"""Fixed-route traversal on the WYS challenge terrain families."""
import json
from pathlib import Path

import torch
from isaaclab.managers import TerminationTermCfg
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi
from isaaclab.utils.warp import raycast_mesh

# Coordinates relative to each tile center, in metres.
STARTS = (-3.35, -3.35, -3.65, -3.65, 0.0, 0.0)
GOALS = (0.0, 0.0, 0.0, 0.0, 3.35, 3.35)


def route_coordinates(env, values):
    return torch.tensor(values, device=env.device)[env.scene.terrain.terrain_types]


def reset_at_route_start(env, env_ids, root_height_m=None, sample_footprint=False):
    robot = env.scene["robot"]
    root = robot.data.default_root_state[env_ids].clone()
    start = env.scene.env_origins[env_ids].clone()
    start[:, 0] += route_coordinates(env, STARTS)[env_ids]
    start[:, 2] += 10
    directions = torch.zeros_like(start)
    directions[:, 2] = -1
    scanner = env.scene["height_scanner"]
    mesh = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
    hit, _, _, _ = raycast_mesh(start, directions, mesh)
    if not torch.isfinite(hit).all():
        raise RuntimeError("A traversal start has no ground surface")
    if root_height_m is not None:
        root[:, 2] = root_height_m
    root[:, :3] += hit
    if sample_footprint:
        # Sample each sole footprint as well as the center ray used for XY.
        x = start.new_tensor((-0.08, -0.03, 0.02, 0.07, 0.12))
        y = start.new_tensor((-0.155, -0.12, -0.085, 0.085, 0.12, 0.155))
        xy = torch.cartesian_prod(x, y)
        rays = start[:, None].expand(-1, len(xy), -1).clone()
        rays[..., :2] += xy
        samples, _, _, _ = raycast_mesh(
            rays.reshape(-1, 3), directions[:, None].expand_as(rays).reshape(-1, 3), mesh
        )
        heights = samples[:, 2].reshape(len(env_ids), -1)
        support_z = heights.masked_fill(~heights.isfinite(), -torch.inf).amax(dim=1)
        root[:, 2] += (support_z - hit[:, 2]).clamp_min(0)

    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)


class RouteVelocityCommand(UniformVelocityCommand):
    """Hiking-style heading and speed tracking for a fixed evaluation route."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.target_xy = torch.zeros(self.num_envs, 2, device=self.device)

    def _resample_command(self, env_ids):
        env = self._env
        env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        self.target_xy[env_ids] = env.scene.env_origins[env_ids, :2]
        finish_x = route_coordinates(env, GOALS)[env_ids]
        # Deterministic lateral samples share the same finish region across policies.
        self.target_xy[env_ids, 0] += finish_x
        self.target_xy[env_ids, 1] += (env_ids // 24 % 10 - 4.5) * 0.04

    def _update_command(self):
        delta = self.target_xy - self.robot.data.root_pos_w[:, :2]
        heading = self.robot.data.heading_w
        forward_error = delta[:, 0] * heading.cos() + delta[:, 1] * heading.sin()
        yaw_error = wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - heading)
        self.vel_command_b[:, 0] = (2.0 * forward_error).clamp(0.0, self.cfg.ranges.lin_vel_x[1])
        self.vel_command_b[:, 1] = 0.0
        self.vel_command_b[:, 2] = (2.0 * yaw_error).clamp(-1.0, 1.0)
        self.vel_command_b[:] *= (delta.norm(dim=1) > 0.4).unsqueeze(1)


@configclass
class RouteVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = RouteVelocityCommand


def reached_route_goal(env):
    command = env.command_manager.get_term("base_velocity")
    delta = command.target_xy - env.scene["robot"].data.root_pos_w[:, :2]
    return delta.norm(dim=1) <= 0.4


def configure_traversal(cfg, root_height_m=None, sample_footprint=False):
    generator = cfg.scene.terrain.terrain_generator
    generator.size = (8.0, 8.0)
    generator.num_rows = 4
    generator.seed = 611
    generator.difficulty_range = (0.15, 0.55)
    cfg.events.reset_base.func = reset_at_route_start
    cfg.events.reset_base.params = {"root_height_m": root_height_m, "sample_footprint": sample_footprint}
    cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    cfg.terminations.route_goal = TerminationTermCfg(func=reached_route_goal)
    cfg.episode_length_s = 15.0
    cfg.commands.base_velocity = RouteVelocityCommandCfg(
        asset_name="robot", resampling_time_range=(1e9, 1e9),
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.60), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)),
    )


@torch.no_grad()
def evaluate_traversal(env, policy, terrain_names, output):
    u = env.unwrapped
    terrain = u.scene.terrain
    index = torch.arange(u.num_envs, device=u.device)
    terrain.terrain_types[:] = index % len(terrain_names)
    terrain.terrain_levels[:] = (index // len(terrain_names)) % 4
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    obs, _ = env.reset()
    status = torch.zeros_like(index)
    for _ in range(u.max_episode_length + 2):
        obs, _, _, _ = env.step(policy(obs))
        manager = u.termination_manager
        fall = manager.get_term("bad_orientation") | manager.get_term("nan_state")
        goal = manager.get_term("route_goal")
        timeout = manager.get_term("time_out")
        current = torch.where(fall, 2, torch.where(goal, 1, torch.where(timeout, 3, 0)))
        status = torch.where(status == 0, current, status)
        if (status != 0).all():
            break
    rows = {}
    for col, name in terrain_names.items():
        counts = torch.bincount(status[terrain.terrain_types == col], minlength=4).tolist()
        rows[name] = dict(unfinished=counts[0], success=counts[1], fall=counts[2], timeout=counts[3], total=sum(counts))
    report = dict(command="hiking_waypoint", max_forward_m_s=0.60, max_yaw_rad_s=1.0,
                  deadline_s=15, goal_radius_m=0.4,
                  start_x_m=dict(zip(terrain_names.values(), STARTS)), goal_x_m=dict(zip(terrain_names.values(), GOALS)),
                  terrain_seed=611, difficulty_range=list(u.cfg.scene.terrain.terrain_generator.difficulty_range),
                  difficulty_rows=4, terrains=rows)
    if "pit" in rows:
        report["gap_layout"] = "wys_pit_two_crossings"
    if "sparse_footholds" in rows:
        report["stepping_stone_section_m"] = 4.5
    print(json.dumps(report, indent=2))
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
