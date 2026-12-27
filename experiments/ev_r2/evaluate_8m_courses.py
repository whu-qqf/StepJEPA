"""Isaac Lab evaluation on the reviewed fixed platform-to-platform grids."""

from __future__ import annotations

import argparse
import hashlib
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
    TERRAIN_ORDER as FULL_ORDER,
    build_course,
)

SPECIAL = ["pyramid_stairs", "pyramid_stairs_inv", "narrow_stepping_stones", "concentric_gaps"]
SPEEDS = (.18, .30, .50, .60)
TERRAIN_ORDER = FULL_ORDER
SUITE = "full"


def _course(name, difficulty):
    course = build_course(name, difficulty, SEED)
    if SUITE != "special" or name != "concentric_gaps":
        return course
    # Keep the two lips exactly four 5 cm triangle edges apart. Three
    # interior vertices form the pit. Never truncate a ring at the platform.
    x, y = np.meshgrid(course.x, course.y, indexing="ij")
    radius = np.rint(np.maximum(abs(x), abs(y)) / RESOLUTION_M).astype(int)
    ground = round((.60 - .30 * difficulty) / RESOLUTION_M)
    rng = np.random.default_rng(SEED)
    course.height.fill(0.)
    course.support.fill(True)
    for lip in range(74, 11, -(ground + 4)):
        pit = (radius < lip) & (radius > lip - 4)
        course.height[pit] = -2.
        course.support[pit] = False
        land = (radius <= lip - 4) & (radius >= max(9, lip - 4 - ground))
        course.height[land] = rng.uniform(-.05, .05)
    pit = ~course.support[:, len(course.y)//2]
    edges = np.flatnonzero(np.diff(pit.astype(int)))
    assert len(edges) and np.all(edges[1::2] - edges[::2] + 1 == 4)
    return course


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
            if SUITE == "flat":
                step = self._env.episode_length_buf
                levels = self._env.scene.terrain.terrain_levels
                self.vel_command_b.zero_()
                self.vel_command_b[:, 0] = self.vel_command_b.new_tensor(SPEEDS)[levels] * (
                    (step >= 100) & (step < 600))
                return
            delta = self.target_xy - self.robot.data.root_pos_w[:, :2]
            heading = self.robot.data.heading_w
            forward_error = delta[:, 0] * heading.cos() + delta[:, 1] * heading.sin()
            yaw_error = wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - heading)
            self.vel_command_b[:, 0] = (2.0 * forward_error).clamp(0.0, .50 if SUITE == "special" else .60)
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
                    course = _course(name, difficulty)
                    mesh = _mesh_from_course(course)
                    origin = np.array([COURSE_LENGTH_M / 2, COURSE_WIDTH_M / 2, 0.0], dtype=np.float64)
                    self._add_sub_terrain(mesh, origin, row, col, self.cfg.sub_terrains[name])

    terrain_cfg = deepcopy(LOCOMOTION_VALIDATION_TERRAINS_CFG)
    original = list(terrain_cfg.sub_terrains.values())
    sub_cfgs = {name: deepcopy(original[i]) for i, name in enumerate(FULL_ORDER[:13])}
    sub_cfgs[FULL_ORDER[13]] = deepcopy(sub_cfgs["stepping_stones"])
    sub_cfgs = {name: sub_cfgs[name] for name in TERRAIN_ORDER}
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
    if SUITE != "flat":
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
        raise ValueError("Environment count must be a multiple of the terrain grid size")
    reps = u.num_envs // (4 * len(TERRAIN_ORDER))
    idx = torch.arange(u.num_envs, device=u.device)
    terrain.terrain_types[:] = torch.div(idx, 4 * reps, rounding_mode="floor")
    terrain.terrain_levels[:] = torch.div(idx % (4 * reps), reps, rounding_mode="floor")
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    return reps


@torch.inference_mode()
def _run_episodes(env, policy, output_path, strategy, occlusion, delay_ms, probe=False):
    u = env.unwrapped
    reps = _set_grid_assignments(env)
    per_env_target = 64 // reps
    if per_env_target * reps != 64:
        raise ValueError("Each terrain difficulty must get exactly 64 episodes")
    obs, _ = env.reset()
    counts = {name: {"success": 0, "fall": 0, "stalled": 0, "total": 0, "progress_sum": 0.0}
              for name in TERRAIN_ORDER}
    env_count = torch.zeros(u.num_envs, dtype=torch.int32, device=u.device)
    # Called inside reward_manager.compute, including the terminal step before reset.
    diag = env.substep_diagnostics
    term = diag.term
    n = len(TERRAIN_ORDER)
    buckets = 10001
    histogram = torch.zeros((n,6,buckets), dtype=torch.long, device=u.device)
    peak = torch.zeros((n,6), device=u.device)
    totals = torch.zeros((n,9), dtype=torch.long, device=u.device)
    vx_sum = torch.zeros(n, dtype=torch.float64, device=u.device)
    vx_count = torch.zeros(n, dtype=torch.long, device=u.device)
    term.queue.applied_delay_histogram.zero_()
    cols = u.scene.terrain.terrain_types
    assert torch.equal(cols,torch.arange(n,device=u.device).repeat_interleave(reps*4))

    def record():
        vx = u.scene["robot"].data.root_lin_vel_b[:, 0].reshape(n, -1)
        valid_vx = (env_count < per_env_target).reshape(n, -1) & vx.isfinite()
        vx_sum.add_(torch.where(valid_vx, vx, 0.).sum(1))
        vx_count.add_(valid_vx.sum(1))
        v = term.reward_substeps().abs().reshape(n,-1,6)
        active = (env_count < per_env_target).repeat_interleave(4).reshape(n,-1,1)
        finite = v.isfinite()
        valid = active & finite.all(-1,keepdim=True)
        v = torch.where(valid,v,0.)
        over = v > 10
        totals[:,0].add_(valid.sum((1,2)))
        totals[:,1].add_((active & ~finite.all(-1,keepdim=True)).sum((1,2)))
        totals[:,2].add_(over.any(-1).sum(1))
        totals[:,3:].add_(over.sum(1))
        torch.maximum(peak,v.amax(1),out=peak)
        idx = (v.transpose(1,2)*100).round().clamp_max(buckets-1).long()
        histogram.scatter_add_(2,idx,valid.transpose(1,2).long().expand_as(idx))

    diag.record = record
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
        term._episode_delay.fill_(delay_ms//5)
        obs, _, dones, _ = env.step(actions)
        if probe and step==11:
            break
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

    applied = term.queue.applied_delay_histogram.tolist()
    assert applied[delay_ms//5] == sum(applied) == (step+1)*u.num_envs, applied
    assert term.queue.reset_queue_errors.sum().item()==0
    assert not diag.samples
    hist = histogram.cpu().numpy()
    values = totals.cpu().numpy()
    peaks = peak.cpu().numpy()
    def summarize(ids):
        samples,bad,any_over,*over = values[ids].sum(0).tolist()
        cdf = hist[ids].sum(0).cumsum(-1)
        assert samples and (cdf[:,-1]==samples).all()
        result = dict(samples_per_joint=samples,invalid_substeps=bad,
                      vx_m_s=float(vx_sum[ids].sum()/vx_count[ids].sum()),
                      six_over10_fraction=any_over/samples,six_over10_ms=any_over*5)
        for j,name in enumerate(term._six_names):
            key = name.removesuffix('_joint')
            result[key+'_over10_fraction'] = over[j]/samples
            result[key+'_over10_ms'] = over[j]*5
            result[key+'_max_rad_s'] = float(peaks[ids,j].max())
            for pct in (95,99):
                result[f'{key}_p{pct}_rad_s'] = float(np.searchsorted(cdf[j],math.ceil(samples*pct/100)))/100
        return result
    if probe:
        assert values[:,0].sum()==12*u.num_envs*4
        print('[PHYSICS PROBE PASS]',applied,summarize(list(range(n))),flush=True)
        return
    if not all(row["total"] == 256 for row in counts.values()):
        raise RuntimeError(f"Incomplete episode allocation: {counts}")
    for i,row in enumerate(counts.values()):
        row.update(summarize([i]))
        row["mean_progress_m"] = row.pop("progress_sum") / row["total"]
    groups = {
        "Continuous (6)": ("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "wave", "random_uniform", "flat"),
        "Stepped (4)": ("pyramid_stairs", "pyramid_stairs_inv", "boxes", "discrete_obstacles"),
        "Sparse (4)": ("stepping_stones", "pallets", "concentric_gaps", "narrow_stepping_stones"),
        "All (14)": tuple(TERRAIN_ORDER),
    }
    if SUITE == "special":
        groups = {"All (4)": tuple(TERRAIN_ORDER)}
    aggregate = {}
    for group, names in groups.items():
        totals = {key: sum(counts[name][key] for name in names) for key in ("success", "fall", "stalled", "total")}
        totals["mean_progress_m"] = sum(counts[name]["mean_progress_m"] * counts[name]["total"] for name in names) / totals["total"]
        aggregate[group] = totals
        totals.update(summarize([TERRAIN_ORDER.index(name) for name in names]))
    report = {
        "strategy": strategy, "suite": SUITE, "occlusion_percent": occlusion, "delay_ms": delay_ms,
        "fixed_gap_lip_width_m": .20 if SUITE == "special" else None,
        "applied_delay_histogram": applied, "reset_queue_errors":0,
        "seed": SEED, "episodes_per_terrain": 256,
        "difficulty_rows": {name: [_difficulty(name, i) for i in range(4)] for name in TERRAIN_ORDER},
        "terrain_section_m": {name: list(_terrain_coordinates(name)[2]) for name in TERRAIN_ORDER},
        "start_goal_x_m": {name: [_terrain_coordinates(name)[0], _terrain_coordinates(name)[1]] for name in TERRAIN_ORDER},
        "goal_radius_m": 0.40, "sample_footprint": True,
        "route_command": {"class": "RouteVelocityCommand", "v_x_max_m_s": .50 if SUITE == "special" else .60, "v_y_m_s": 0.0, "yaw_rate_range_rad_s": [-1.0, 1.0]},
        "episode_length_s": 120.0, "early_fall_exclusion_s": 0.0,
        "statistics": counts, "groups": aggregate,
    }
    report["checkpoint_sha256"] = CHECKPOINT_SHA
    tmp=Path(output_path).with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2,allow_nan=False) + "\n")
    tmp.replace(output_path)
    print(json.dumps({"strategy": strategy, "occlusion_percent": occlusion,
                      "groups": aggregate, "output": str(output_path)}, indent=2), flush=True)
    return report


@torch.inference_mode()
def _run_flat(env, policy, args):
    """Capture pre-reset motion. Include the last physical step of each fall."""
    u = env.unwrapped
    reps = _set_grid_assignments(env)
    obs, _ = env.reset()
    diag = env.substep_diagnostics
    term = diag.term
    term.queue.applied_delay_histogram.zero_()
    robot = u.scene["robot"].data
    origin = robot.root_pos_w[:, :2].clone()
    yaw0 = robot.heading_w.clone()
    active = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
    speed = origin.new_tensor(SPEEDS)[u.scene.terrain.terrain_levels]
    frames, velocities, masks, errors = [], [], [], []

    def record():
        command = u.command_manager.get_term("base_velocity").command
        expected = torch.zeros_like(command)
        if 100 <= step < 600:
            expected[:, 0] = speed
        errors.append(torch.where(active[:, None], (command - expected).abs(), 0.).amax())
        masks.append(active.clone())
        velocities.append(term.reward_substeps().clone())
        yaw = robot.heading_w - yaw0
        frames.append(torch.cat((robot.root_pos_w[:, :2] - origin,
                                 torch.atan2(yaw.sin(), yaw.cos())[:, None]), 1))

    diag.record = record
    for step in range(800):
        term._episode_delay.fill_(args.delay_ms // 5)
        obs, _, dones, _ = env.step(policy(obs))
        active &= ~dones.reshape(-1).bool()
    assert torch.stack(errors).amax().item() == 0, "Flat speed protocol mismatch"
    applied = term.queue.applied_delay_histogram.tolist()
    assert applied[args.delay_ms//5] == sum(applied) == 800 * u.num_envs
    assert term.queue.reset_queue_errors.sum().item() == 0
    xyz = torch.stack(frames).cpu().numpy()
    valid = torch.stack(masks).cpu().numpy()
    dq = torch.stack(velocities).abs().cpu().numpy()
    complete = active.cpu().numpy()
    counts = {}
    for i, value in enumerate(SPEEDS):
        section = slice(i*reps, (i+1)*reps)
        v = dq[:, section][valid[:, section]].reshape(-1, 6)
        assert np.isfinite(v).all()
        done = complete[section]
        pose = xyz[:, section][:, done]
        stop = np.linalg.norm(pose[600:, :, :2] - pose[599, :, :2], axis=2)
        def mean(x):
            return float(x.mean()) if x.size else None
        row = dict(total=reps, success=int(done.sum()), fall=int((~done).sum()), stalled=0,
                   command_m_s=value, vx_m_s=mean((pose[599, :, 0]-pose[99, :, 0])/10),
                   lateral_m=mean(pose[-1, :, 1]), abs_lateral_m=mean(abs(pose[-1, :, 1])),
                   yaw_deg=mean(np.degrees(pose[-1, :, 2])),
                   abs_yaw_deg=mean(abs(np.degrees(pose[-1, :, 2]))),
                   stop_distance_m=mean(stop.max(0)), samples_per_joint=len(v),
                   six_over10_fraction=float((v>10).any(1).mean()), invalid_substeps=0)
        for j, name in enumerate(term._six_names):
            key = name.removesuffix("_joint")
            row[key+"_max_rad_s"] = float(v[:, j].max())
            row[key+"_over10_fraction"] = float((v[:, j]>10).mean())
        counts[f"{value:.2f}"] = row
    result = dict(strategy=args.strategy, suite="flat", delay_ms=args.delay_ms, seed=SEED,
                  command_seconds=[2,10,4], heading_feedback=False, occlusion_percent=args.occlusion,
                  applied_delay_histogram=applied, reset_queue_errors=0, statistics=counts)
    result["checkpoint_sha256"] = CHECKPOINT_SHA
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print("[FLAT PASS]", args.output, flush=True)


def main():
    global SUITE, TERRAIN_ORDER, CHECKPOINT_SHA
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--delay-ms",type=int,choices=(0,5,10,15),required=True)
    parser.add_argument("--suite", choices=("full", "special", "flat"), default="full")
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--wys-actor-encoding", action="store_true")
    parser.add_argument("--mode", choices=("elev_support", "depth8_only"))
    parser.add_argument("--bev", type=Path)
    parser.add_argument("--occlusion", type=int, choices=(0, 50), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=224)
    AppLauncher.add_app_launcher_args(parser)
    args, hydra_args = parser.parse_known_args()
    CHECKPOINT_SHA = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    SUITE = args.suite
    TERRAIN_ORDER = {"full": FULL_ORDER, "special": SPECIAL, "flat": ["flat"]}[SUITE]
    sys.argv = [sys.argv[0], *hydra_args]
    app = AppLauncher(args).app
    try:
        import fpm  # noqa: F401
        from isaaclab_tasks.utils.hydra import hydra_task_config
        from common import make_env_and_policy
        from fpm.guidewalk_policy import load_guidewalk_student

        task = "FPM-G1-Play-v0"

        @hydra_task_config(task, "rsl_rl_cfg_entry_point")
        def run(env_cfg, agent_cfg):
            env_cfg = _configure_environment(env_cfg, agent_cfg, args.num_envs)
            env = None
            try:
                if args.student:
                    bev = SRC / "deploy/stepjepa/weights/bev_sru_checkpoint.pt"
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
                        substep_action_delay=True, action_delay_jitter=0., action_delay_max_ms=30.,
                    )
                    env.evaluation_occlusion = args.occlusion
                    env.cached = None
                    obs, _ = env.reset()
                    student = load_guidewalk_student(mode, args.checkpoint, obs, env.num_actions, env.device)
                    policy = student.act_inference
                else:
                    raise ValueError("Pass --student for the paired protocol")

                # Verify every row/column before recording.
                _set_grid_assignments(env)
                origins = env.unwrapped.scene.terrain.terrain_origins
                if origins.shape[:2] != (4, len(TERRAIN_ORDER)):
                    raise RuntimeError(f"Unexpected terrain origin grid {origins.shape}")
                torch.cuda.synchronize(env.device)
                if SUITE == "flat":
                    _run_flat(env, policy, args)
                else:
                    _run_episodes(env, policy, args.output, args.strategy, args.occlusion,args.delay_ms,args.probe)
            finally:
                if env is not None:
                    env.close()

        run()
    finally:
        app.close()


if __name__ == "__main__":
    main()
