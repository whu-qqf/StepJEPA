"""Isaac Lab evaluation on the reviewed fixed platform-to-platform grids."""

from __future__ import annotations

import argparse
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
SRC = ROOT.parents[1]
sys.path.insert(0, str(SRC / "stepjepa/scripts"))

from fixed_course_terrain import (  # noqa: E402
    COURSE_LENGTH_M,
    COURSE_WIDTH_M,
    DIFFICULTY_RANGE,
    NARROW_PARAMETERS,
    NARROW_START_X,
    NARROW_GOAL_X,
    NARROW_TERRAIN_X,
    RESOLUTION_M,
    SEED,
    STANDARD_GOAL_X,
    STANDARD_START_X,
    STANDARD_TERRAIN_X,
    TERRAIN_ORDER,
    build_course,
)


def _mesh_from_course(course):
    """Triangulate the exact 5 cm height grid without altering its elevations."""
    xx, yy = np.meshgrid(course.x - course.x[0], course.y - course.y[0], indexing="ij")
    vertices = np.column_stack((xx.ravel(), yy.ravel(), course.height.ravel())).astype(np.float32)
    nx, ny = course.height.shape
    i = np.arange((nx - 1) * (ny - 1), dtype=np.int64)
    row = i // (ny - 1)
    col = i % (ny - 1)
    a = row * ny + col
    b = a + ny
    c = b + 1
    d = a + 1
    faces = np.empty((2 * len(i), 3), dtype=np.int64)
    faces[0::2] = np.column_stack((a, c, d))
    faces[1::2] = np.column_stack((a, b, c))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.fix_normals()
    return mesh


def _difficulty(name, row):
    if name == "narrow_stepping_stones":
        return float(np.linspace(*NARROW_PARAMETERS["difficulty_range"], 4)[row])
    return float(np.linspace(*DIFFICULTY_RANGE, 4)[row])


def _terrain_coordinates(name):
    if name == "narrow_stepping_stones":
        return NARROW_START_X, NARROW_GOAL_X, NARROW_TERRAIN_X
    return STANDARD_START_X, STANDARD_GOAL_X, STANDARD_TERRAIN_X


def _reset_to_course_start(env, env_ids, root_height_m=None, sample_footprint=True):
    from isaaclab.utils.warp import raycast_mesh

    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    origins = unwrapped.scene.env_origins[env_ids]
    columns = unwrapped.scene.terrain.terrain_types[env_ids]
    starts = origins.new_tensor([_terrain_coordinates(name)[0] for name in TERRAIN_ORDER])[columns]
    root = robot.data.default_root_state[env_ids].clone()
    root[:, :2] = origins[:, :2]
    root[:, 0] += starts
    rays = root[:, :3].clone()
    rays[:, 2] += 10.0
    directions = torch.zeros_like(rays)
    directions[:, 2] = -1.0
    scanner = unwrapped.scene["height_scanner"]
    mesh = scanner.meshes[scanner.cfg.mesh_prim_paths[0]]
    hit, _, _, _ = raycast_mesh(rays, directions, mesh)
    if not torch.isfinite(hit).all():
        bad = env_ids[~torch.isfinite(hit).all(dim=-1)].tolist()
        raise RuntimeError(f"No terrain surface below route start for envs {bad[:8]}")
    root[:, 2] += hit[:, 2]
    if root_height_m is not None:
        root[:, 2] = origins[:, 2] + root_height_m
    if sample_footprint:
        offsets = root.new_tensor([
            [-0.08, -0.155], [-0.08, -0.12], [-0.08, -0.085], [-0.08, 0.085], [-0.08, 0.12], [-0.08, 0.155],
            [-0.03, -0.155], [-0.03, -0.12], [-0.03, -0.085], [-0.03, 0.085], [-0.03, 0.12], [-0.03, 0.155],
            [0.02, -0.155], [0.02, -0.12], [0.02, -0.085], [0.02, 0.085], [0.02, 0.12], [0.02, 0.155],
            [0.07, -0.155], [0.07, -0.12], [0.07, -0.085], [0.07, 0.085], [0.07, 0.12], [0.07, 0.155],
            [0.12, -0.155], [0.12, -0.12], [0.12, -0.085], [0.12, 0.085], [0.12, 0.12], [0.12, 0.155],
        ])
        sample_rays = rays[:, None, :].expand(-1, len(offsets), -1).clone()
        sample_rays[..., :2] += offsets[None]
        sample_hits, _, _, _ = raycast_mesh(
            sample_rays.reshape(-1, 3),
            directions[:, None, :].expand_as(sample_rays).reshape(-1, 3), mesh,
        )
        heights = sample_hits[:, 2].reshape(len(env_ids), -1)
        support_z = heights.masked_fill(~heights.isfinite(), -torch.inf).amax(dim=1)
        root[:, 2] += (support_z - hit[:, 2]).clamp_min(0)
    robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)


def _reached_goal(env):
    command = env.command_manager.get_term("base_velocity")
    return (command.target_xy - env.scene["robot"].data.root_pos_w[:, :2]).norm(dim=1) <= 0.40


def _make_route_command():
    from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.math import wrap_to_pi

    class RouteVelocityCommand(UniformVelocityCommand):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.target_xy = torch.zeros(self.num_envs, 2, device=self.device)

        def _resample_command(self, env_ids):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
            env = self._env
            self.target_xy[ids] = env.scene.env_origins[ids, :2]
            cols = env.scene.terrain.terrain_types[ids]
            goals = env.scene.env_origins.new_tensor([_terrain_coordinates(name)[1] for name in TERRAIN_ORDER])[cols]
            self.target_xy[ids, 0] += goals

        def _update_command(self):
            delta = self.target_xy - self.robot.data.root_pos_w[:, :2]
            heading = self.robot.data.heading_w
            forward_error = delta[:, 0] * heading.cos() + delta[:, 1] * heading.sin()
            yaw_error = wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - heading)
            self.vel_command_b[:, 0] = (2.0 * forward_error).clamp(0.0, 0.60)
            self.vel_command_b[:, 1] = 0.0
            self.vel_command_b[:, 2] = (2.0 * yaw_error).clamp(-1.0, 1.0)
            self.vel_command_b[:] *= (delta.norm(dim=1) > 0.40).unsqueeze(1)

    @configclass
    class RouteVelocityCommandCfg(UniformVelocityCommandCfg):
        class_type: type = RouteVelocityCommand

    return RouteVelocityCommandCfg


def _configure_environment(env_cfg, agent_cfg, num_envs):
    from isaaclab.managers import TerminationTermCfg
    from isaaclab.utils import configclass
    from fpm.terrains import LOCOMOTION_VALIDATION_TERRAINS_CFG
    from isaaclab.terrains.terrain_generator import TerrainGenerator as IsaacTerrainGenerator

    class ReviewedGridGenerator(IsaacTerrainGenerator):
        def _generate_curriculum_terrains(self):
            names = list(self.cfg.sub_terrains)
            if names != TERRAIN_ORDER:
                raise RuntimeError(f"Terrain columns differ from reviewed order: {names}")
            for col, name in enumerate(names):
                for row in range(self.cfg.num_rows):
                    difficulty = _difficulty(name, row)
                    course = build_course(name, difficulty, SEED)
                    mesh = _mesh_from_course(course)
                    origin = np.array([COURSE_LENGTH_M / 2, COURSE_WIDTH_M / 2, 0.0], dtype=np.float64)
                    self._add_sub_terrain(mesh, origin, row, col, self.cfg.sub_terrains[name])

    terrain_cfg = deepcopy(LOCOMOTION_VALIDATION_TERRAINS_CFG)
    original = list(terrain_cfg.sub_terrains.values())
    sub_cfgs = {name: deepcopy(original[i]) for i, name in enumerate(TERRAIN_ORDER[:13])}
    sub_cfgs[TERRAIN_ORDER[13]] = deepcopy(sub_cfgs["stepping_stones"])
    for cfg in sub_cfgs.values():
        cfg.proportion = 1.0 / len(TERRAIN_ORDER)
    terrain_cfg.sub_terrains = sub_cfgs
    terrain_cfg.class_type = ReviewedGridGenerator
    terrain_cfg.size = (COURSE_LENGTH_M, COURSE_WIDTH_M)
    terrain_cfg.num_rows = 4
    terrain_cfg.num_cols = len(TERRAIN_ORDER)
    terrain_cfg.horizontal_scale = RESOLUTION_M
    terrain_cfg.vertical_scale = 0.005
    terrain_cfg.slope_threshold = None
    terrain_cfg.curriculum = True
    terrain_cfg.use_cache = False
    terrain_cfg.seed = SEED
    terrain_cfg.difficulty_range = DIFFICULTY_RANGE
    env_cfg.scene.terrain.terrain_generator = terrain_cfg
    env_cfg.scene.terrain.max_init_terrain_level = 3
    if hasattr(env_cfg, "curriculum") and hasattr(env_cfg.curriculum, "terrain_levels"):
        env_cfg.curriculum.terrain_levels = None
    if hasattr(env_cfg, "curriculum") and hasattr(env_cfg.curriculum, "gravity_offset_level"):
        env_cfg.curriculum.gravity_offset_level = None
    env_cfg.scene.num_envs = num_envs
    env_cfg.scene.terrain.debug_vis = False
    env_cfg.seed = SEED
    env_cfg.episode_length_s = 120.0
    env_cfg.events.reset_base.func = _reset_to_course_start
    env_cfg.events.reset_base.params = {"sample_footprint": True}
    env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    env_cfg.terminations.route_goal = TerminationTermCfg(func=_reached_goal)
    command_cls = _make_route_command()
    env_cfg.commands.base_velocity = command_cls(
        asset_name="robot", resampling_time_range=(1e9, 1e9),
        ranges=command_cls.Ranges(lin_vel_x=(0.0, 0.60), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)),
    )
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.rel_turning_envs = 0.0
    env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.base_velocity.debug_vis = False
    agent_cfg.seed = SEED
    return env_cfg


def _set_grid_assignments(env):
    u = env.unwrapped
    terrain = u.scene.terrain
    if u.num_envs % (4 * len(TERRAIN_ORDER)):
        raise ValueError("Environment count must be a multiple of 56")
    reps = u.num_envs // (4 * len(TERRAIN_ORDER))
    idx = torch.arange(u.num_envs, device=u.device)
    terrain.terrain_types[:] = torch.div(idx, 4 * reps, rounding_mode="floor")
    terrain.terrain_levels[:] = torch.div(idx % (4 * reps), reps, rounding_mode="floor")
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    return reps


@torch.inference_mode()
def _run_episodes(env, policy, output_path, strategy, occlusion):
    u = env.unwrapped
    reps = _set_grid_assignments(env)
    per_env_target = 64 // reps
    if per_env_target * reps != 64:
        raise ValueError("Each terrain difficulty must get exactly 64 episodes")
    obs, _ = env.reset()
    counts = {name: {"success": 0, "fall": 0, "stalled": 0, "total": 0, "progress_sum": 0.0}
              for name in TERRAIN_ORDER}
    env_count = torch.zeros(u.num_envs, dtype=torch.int32, device=u.device)
    progress = torch.zeros(u.num_envs, device=u.device)
    max_steps = u.max_episode_length + 2 + (per_env_target - 1) * 6000
    for step in range(max_steps):
        robot = u.scene["robot"].data
        cols = u.scene.terrain.terrain_types
        starts = robot.root_pos_w.new_tensor([_terrain_coordinates(name)[0] for name in TERRAIN_ORDER])[cols]
        dx = robot.root_pos_w[:, 0] - u.scene.env_origins[:, 0] - starts
        limits = robot.root_pos_w.new_tensor([
            _terrain_coordinates(name)[1] - _terrain_coordinates(name)[0] for name in TERRAIN_ORDER
        ])[cols]
        progress = torch.maximum(progress, dx.clamp_min(0.0).minimum(limits))
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        done_ids = dones.nonzero(as_tuple=False).flatten()
        if len(done_ids):
            manager = u.termination_manager
            fell = manager.get_term("bad_orientation") | manager.get_term("nan_state")
            succeeded = manager.get_term("route_goal")
            timed_out = manager.get_term("time_out")
            for idx in done_ids.tolist():
                if env_count[idx] >= per_env_target:
                    continue
                name = TERRAIN_ORDER[int(cols[idx].item())]
                row = counts[name]
                row["total"] += 1
                row["progress_sum"] += float(progress[idx].item())
                if bool(succeeded[idx].item()):
                    row["success"] += 1
                elif bool(fell[idx].item()):
                    row["fall"] += 1
                elif bool(timed_out[idx].item()):
                    row["stalled"] += 1
                else:
                    raise RuntimeError(f"Episode ended without a terminal reason: env={idx}")
                env_count[idx] += 1
                progress[idx] = 0.0
            if bool((env_count >= per_env_target).all()):
                break
        if step and step % 2000 == 0:
            completed = int(env_count.sum().item())
            print(f"[PROGRESS] step={step} episodes={completed}/{256 * len(TERRAIN_ORDER)}",
                  flush=True)
    else:
        raise RuntimeError(f"Evaluation exceeded the {max_steps}-step safety bound")

    if not all(row["total"] == 256 for row in counts.values()):
        raise RuntimeError(f"Incomplete episode allocation: {counts}")
    for row in counts.values():
        row["mean_progress_m"] = row.pop("progress_sum") / row["total"]
    groups = {
        "Continuous (6)": ("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "wave", "random_uniform", "flat"),
        "Stepped (4)": ("pyramid_stairs", "pyramid_stairs_inv", "boxes", "discrete_obstacles"),
        "Sparse (4)": ("stepping_stones", "pallets", "concentric_gaps", "narrow_stepping_stones"),
        "All (14)": tuple(TERRAIN_ORDER),
    }
    aggregate = {}
    for group, names in groups.items():
        totals = {key: sum(counts[name][key] for name in names) for key in ("success", "fall", "stalled", "total")}
        totals["mean_progress_m"] = sum(counts[name]["mean_progress_m"] * counts[name]["total"] for name in names) / totals["total"]
        aggregate[group] = totals
    report = {
        "strategy": strategy, "occlusion_percent": occlusion,
        "seed": SEED, "episodes_per_terrain": 256,
        "difficulty_rows": {name: [_difficulty(name, i) for i in range(4)] for name in TERRAIN_ORDER},
        "terrain_section_m": {name: list(_terrain_coordinates(name)[2]) for name in TERRAIN_ORDER},
        "start_goal_x_m": {name: [_terrain_coordinates(name)[0], _terrain_coordinates(name)[1]] for name in TERRAIN_ORDER},
        "goal_radius_m": 0.40, "sample_footprint": True,
        "route_command": {"class": "RouteVelocityCommand", "v_x_max_m_s": 0.60, "v_y_m_s": 0.0, "yaw_rate_range_rad_s": [-1.0, 1.0]},
        "episode_length_s": 120.0, "early_fall_exclusion_s": 0.0,
        "statistics": counts, "groups": aggregate,
    }
    Path(output_path).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"strategy": strategy, "occlusion_percent": occlusion,
                      "groups": aggregate, "output": str(output_path)}, indent=2), flush=True)
    return report


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--hiking", action="store_true")
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--wys-actor-encoding", action="store_true")
    parser.add_argument("--mode", choices=("elev_support", "depth8_only", "bev_full"))
    parser.add_argument("--bev", type=Path)
    parser.add_argument("--occlusion", type=int, choices=(0, 50), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=224)
    AppLauncher.add_app_launcher_args(parser)
    args, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], *hydra_args]
    app = AppLauncher(args).app
    try:
        import gymnasium as gym
        import fpm  # noqa: F401
        from isaaclab_tasks.utils.hydra import hydra_task_config
        from common import make_env_and_policy
        from fpm.guidewalk_policy import load_guidewalk_student
        from fpm.terrains import LOCOMOTION_VALIDATION_TERRAINS_CFG

        task = "FPM-G1-Play-v0"

        @hydra_task_config(task, "rsl_rl_cfg_entry_point")
        def run(env_cfg, agent_cfg):
            env_cfg = _configure_environment(env_cfg, agent_cfg, args.num_envs)
            checkpoint = str(args.checkpoint) if args.checkpoint else "/workspace/StepJEPA/stepjepa/weights/wys_teacher/model_30000.pt"
            bev = "/workspace/StepJEPA/deploy/stepjepa/weights/bev_sru_checkpoint.pt"
            env = None
            try:
                if args.hiking:
                    from hiking_onnx import make_hiking_policy
                    model_dir = "/workspace/jepa_elevation/experiments/wys_six_gap/policy/hiking_official/data&model/checkpoints/parkour_onboard_preview_stair"
                    urdf = "/workspace/superlocomotion/external/InstinctLab/source/instinctlab/instinctlab/tasks/parkour/urdf/g1_29dof_torsoBase_popsicle_with_shoe.urdf"
                    env, policy, _ = make_hiking_policy(task, env_cfg, model_dir, args.device,
                                                       evaluation_occlusion=args.occlusion, urdf_path=urdf)
                elif args.student:
                    mode = args.mode
                    if mode is None or args.checkpoint is None:
                        raise ValueError("Student evaluation requires --mode and --checkpoint")
                    teacher_checkpoint = str(SRC / "stepjepa/weights/wys_teacher/model_30000.pt")
                    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
                    env, _, _ = make_env_and_policy(
                        task, env_cfg, agent_cfg, teacher_checkpoint, args.device,
                        bev_checkpoint=None if mode == "depth8_only" else str(args.bev or bev),
                        closed_loop_mode=mode, wys_actor_encoding=args.wys_actor_encoding,
                        equivariant_fpm=bool(saved.get("equivariant_fpm", False)),
                    )
                    env.evaluation_occlusion = args.occlusion
                    env.cached = None
                    obs, _ = env.reset()
                    student = load_guidewalk_student(mode, args.checkpoint, obs, env.num_actions, env.device)
                    policy = student.act_inference
                else:
                    env, policy, _ = make_env_and_policy(task, env_cfg, agent_cfg, checkpoint, args.device)

                # Assign reviewed row/column indices before initial reset, then verify
                # that all 56 mesh origins belong to the expected course cells.
                _set_grid_assignments(env)
                origins = env.unwrapped.scene.terrain.terrain_origins
                if origins.shape[:2] != (4, 14):
                    raise RuntimeError(f"Unexpected terrain origin grid {origins.shape}")
                torch.cuda.synchronize(env.device)
                _run_episodes(env, policy, args.output, args.strategy, args.occlusion)
            finally:
                if env is not None:
                    env.close()

        run()
    finally:
        app.close()


if __name__ == "__main__":
    main()
