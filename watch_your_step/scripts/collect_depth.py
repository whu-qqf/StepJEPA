"""Collect clean, ground-only ray depth alongside the original WYS terrain map.

Does not replace policy terrain inputs or train PPO/FPM. Samples are recorded
at s_t before a_t; done flags describe transition t -> t+1 (possibly autoreset).
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--shard_steps", type=int, default=50)
parser.add_argument("--motion", choices=["zero", "policy"], default="zero")
parser.add_argument("--terrain", choices=["plane", "training", "slope", "stairs", "boxes"], default="plane")
parser.add_argument("--terrain-key", help="Exact WYS training or locomotion evaluation terrain key.")
parser.add_argument("--seed", type=int, default=17)
parser.add_argument("--camera_config", choices=["legacy", "hiking"], default="legacy",
                    help="hiking uses pinned upstream crop/blur/history/delay and robot self-occlusion.")
parser.add_argument("--episode_length_s", type=float, default=None, help="Optional episode duration for reset validation.")
parser.add_argument("--rssm_checkpoint", type=Path, help="Feed reconstructed elevation to WYS after Hiking history warm-up.")
parser.add_argument("--record_reward", action="store_true", help="Record reward[t] for action[t] -> next state; never synthesize missing reward.")
parser.add_argument("--rssm_cold_start", action="store_true")
parser.add_argument("--rssm_crop_rear", action="store_true", help="Limit the map to 30 cm behind the torso.")
parser.add_argument("--stairs_speed", type=float, default=.30)
parser.add_argument("--stairs_start_x", type=float)
parser.add_argument("--straight_stairs", choices=("up", "down"))
parser.add_argument("--emc_unet", action="store_true")
parser.add_argument("--rssm_video", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if min(args.steps, args.num_envs, args.shard_steps) < 1:
    parser.error("steps, num_envs and shard_steps must be positive")
if args.motion == "policy" and (args.checkpoint is None or not args.checkpoint.is_file()):
    parser.error("--motion policy requires an existing --checkpoint")
if args.rssm_checkpoint and (args.motion != "policy" or args.camera_config != "hiking" or not args.rssm_checkpoint.is_file()):
    parser.error("--rssm_checkpoint requires an existing file, --motion policy and --camera_config hiking")
if args.output.exists():
    parser.error("--output must be a new directory, to avoid mixing runs")
if args.rssm_cold_start and not args.rssm_checkpoint:
    parser.error("--rssm_cold_start requires --rssm_checkpoint")
if args.rssm_video:
    if not args.rssm_checkpoint:
        parser.error("--rssm_video requires --rssm_checkpoint")
    args.enable_cameras = True
if args.rssm_crop_rear and not args.rssm_cold_start:
    parser.error("--rssm_crop_rear requires --rssm_cold_start")
if args.straight_stairs and args.terrain != "stairs":
    parser.error("--straight_stairs requires --terrain stairs")
if args.emc_unet and (not args.rssm_cold_start or args.num_envs != 1):
    parser.error("--emc_unet requires --rssm_cold_start and one environment")
app = AppLauncher(args).app

import json
import platform
import subprocess
import time

import gymnasium as gym
import numpy as np
import torch
from common import make_env_and_policy

from isaaclab.sensors import RayCasterCameraCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab_tasks.utils import load_cfg_from_registry

from fpm.depth_geometry import backproject, inverse, rasterize, rotate, yaw_quaternion
from fpm.env_cfg import FpmEnvCfg_PLAY
from fpm.vecenv import FiniteRslRlVecEnvWrapper

PROFILE = Path("/workspace/superlocomotion/experiments/g1_camera_reference/camera_profile.json")


def save_shard(out, number, rows):
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    name = f"shard_{number:05d}.npz"
    np.savez_compressed(out / name, **arrays)
    return {"file": name, "steps": len(rows), "samples": len(rows) * args.num_envs}


def plot_example(out, sample):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    items = [("Optical depth (m)", sample["depth_m"][0]),
             ("GT relative height (m)", sample["height_m"][0]),
             ("Projected depth (m)", sample["projected_height_m"][0]),
             ("Projection - GT (m)", sample["projected_height_m"][0] - sample["height_m"][0])]
    height_min, height_max = np.nanmin(items[1][1]), np.nanmax(items[1][1])
    if height_max-height_min < .001:
        height_min -= .001
        height_max += .001
    for i, (ax, (title, value)) in enumerate(zip(axes, items)):
        limits = {"vmin": height_min, "vmax": height_max} if i in (1, 2) else {}
        im = ax.imshow(value, origin="upper" if i == 0 else "lower", **limits)
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "geometry_example.png", dpi=140)
    plt.close(fig)


def main():
    profile = json.loads(PROFILE.read_text())
    cfg = FpmEnvCfg_PLAY()
    if args.headless:
        cfg.commands.base_velocity.debug_vis = False
    if args.episode_length_s is not None:
        if args.episode_length_s <= 0:
            raise ValueError("episode_length_s must be positive")
        cfg.episode_length_s = args.episode_length_s
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    if args.device:
        cfg.sim.device = args.device
    cfg.curriculum.terrain_levels = None
    cfg.curriculum.gravity_offset_level = None
    if args.terrain_key:
        from copy import deepcopy
        from fpm.terrains import LOCOMOTION_VALIDATION_TERRAINS_CFG, TRAINING_TERRAINS_CFG

        generator = deepcopy(cfg.scene.terrain.terrain_generator)
        candidates = {**LOCOMOTION_VALIDATION_TERRAINS_CFG.sub_terrains, **generator.sub_terrains}
        if args.terrain_key == "sparse_footholds":
            import traversal
            from fpm.terrains.hf_terrains import platform_course

            tile = deepcopy(TRAINING_TERRAINS_CFG.sub_terrains["stepping_stones"])
            tile.platform_width = 0.0
            tile.function = platform_course
            candidates[args.terrain_key] = tile
        if args.terrain_key not in candidates:
            raise ValueError(f"Unknown WYS terrain: {args.terrain_key}")
        tile = deepcopy(candidates[args.terrain_key])
        tile.proportion = 1.
        generator.sub_terrains = {args.terrain_key: tile}
        generator.seed = args.seed
        generator.num_rows = generator.num_cols = 2
        generator.curriculum = False
        if args.terrain_key == "flat":
            generator.size = (8. + .1 * (args.seed % 1000), 8.)
        cfg.scene.terrain.terrain_generator = generator
        if args.terrain_key == "sparse_footholds":
            traversal.STARTS = (-2.90,)
            traversal.GOALS = (2.90,)
            traversal.configure_traversal(cfg)
            generator.seed = args.seed
            generator.num_cols = 1
            generator.horizontal_scale = 0.05
            generator.difficulty_range = (0., 0.65)
    elif args.terrain == "plane":
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    else:
        generator = cfg.scene.terrain.terrain_generator
        generator.seed = args.seed
        generator.num_rows = 2
        generator.num_cols = 2
        generator.curriculum = False
        if args.terrain != "training":
            # Select from the existing WYS terrain definitions, without inventing
            # separate slope/stair meshes for this experiment.
            token = args.terrain
            candidates = {k: v for k, v in generator.sub_terrains.items() if token in k}
            if not candidates:
                raise ValueError(f"No WYS terrain matches {token}: {list(generator.sub_terrains)}")
            generator.sub_terrains = candidates
            for terrain in candidates.values():
                terrain.proportion = 1 / len(candidates)
    if args.straight_stairs:
        stairs = candidates["pyramid_stairs"]
        stairs.step_height_range = (.14, .14)
        stairs.step_width_range = (.30, .30)
        stairs.proportion = 1.0
        generator.sub_terrains = {"pyramid_stairs": stairs}
        down = args.straight_stairs == "down"
        start_x, start_z = (.55, 0.) if down else (-3.25, -1.12)
        if args.stairs_start_x is not None:
            start_x = args.stairs_start_x
        cfg.events.reset_base.params["pose_range"] = {
            "x": (start_x, start_x), "y": (0., 0.), "z": (start_z, start_z), "yaw": (0., 0.),
        }
        command = cfg.commands.base_velocity
        command.rel_standing_envs = command.rel_turning_envs = 0.
        command.heading_command = True
        command.rel_heading_envs = 1.
        command.heading_control_stiffness = 1.
        command.ranges.heading = (0., 0.)
        command.ranges.lin_vel_x = (args.stairs_speed, args.stairs_speed)
        command.ranges.lin_vel_y = (0., 0.)
        command.ranges.ang_vel_z = (-.4, .4)
        command.debug_vis = False
    cfg.scene.terrain.max_init_terrain_level = 0
    if "velocity_range" in cfg.events.reset_base.params:
        cfg.events.reset_base.params["velocity_range"] = {
            key: (0., 0.) for key in cfg.events.reset_base.params["velocity_range"]}
    cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.foothold_scan.params.update(train_fpm=False)
    cfg.scene.depth_camera = RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link", update_period=.02,
        mesh_prim_paths=["/World/ground"], max_distance=10.,
        data_types=["distance_to_image_plane"], depth_clipping_behavior="none",
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=tuple(profile["translation_m"]),
            rot=tuple(profile["rotation_wxyz_source"]), convention="world"),
        pattern_cfg=PinholeCameraPatternCfg.from_intrinsic_matrix(
            profile["sim_K_row_major"], width=64, height=36, focal_length=1.),
    )
    hiking = None
    if args.camera_config == "hiking":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jepa_elevation"))
        from jepa_elevation import hiking_camera as hiking
        cfg.scene.depth_camera = hiking.camera_cfg()
        profile = hiking.profile_dict(cfg.scene.depth_camera, profile)
        # Ground-only rays are privileged diagnostics for body-occlusion labels,
        # never an extra model observation.
        cfg.scene.depth_ground_reference = RayCasterCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link", update_period=.02,
            mesh_prim_paths=["/World/ground"], max_distance=10.,
            data_types=["distance_to_image_plane"], depth_clipping_behavior="none",
            offset=RayCasterCameraCfg.OffsetCfg(pos=tuple(profile["translation_m"]),
                rot=tuple(profile["rotation_wxyz_source"]), convention="world"),
            pattern_cfg=PinholeCameraPatternCfg.from_intrinsic_matrix(
                profile["sim_K_row_major"], width=64, height=36, focal_length=1.),
        )
    if args.motion == "policy":
        agent = load_cfg_from_registry("FPM-G1-Play-v0", "rsl_rl_cfg_entry_point")
        env, policy, _ = make_env_and_policy("FPM-G1-Play-v0", cfg, agent, str(args.checkpoint), args.device,
                                             render_mode="rgb_array" if args.rssm_video else None)
    else:
        env = FiniteRslRlVecEnvWrapper(gym.make("FPM-G1-Play-v0", cfg=cfg))
        policy = lambda obs: torch.zeros((args.num_envs, env.unwrapped.action_manager.total_action_dim),
                                         device=env.unwrapped.device)
    u = env.unwrapped
    camera, scanner, robot = u.scene["depth_camera"], u.scene["height_scanner"], u.scene["robot"]
    hiking_term, hiking_params = hiking.delayed_observation(u) if hiking else (None, None)
    reconstruction = None
    if args.rssm_checkpoint:
        from jepa_elevation.wys_map_input import WYSReconstruction
        if args.emc_unet:
            from jepa_elevation.wys_emc_input import WYSEMCReconstruction
            reconstruction = WYSEMCReconstruction(args.rssm_checkpoint, u)
        else:
            reconstruction = WYSReconstruction(args.rssm_checkpoint, u)
    closed_loop_steps = 0
    closed_loop_resets = 0
    patch_difference = 0.
    distance = 0.
    torso_id = robot.find_bodies("torso_link")[0][0]
    args.output.mkdir(parents=True)
    if args.rssm_video:
        from rssm_video import RSSMVideo, FootElevationVideo
        video = (FootElevationVideo(args.output, u.step_dt, args.straight_stairs)
                 if args.straight_stairs else RSSMVideo(args.output, u.step_dt))
        if args.emc_unet:
            video.method_label = "Elev-JEPA + WYS"
    (args.output / "camera_profile.json").write_text(json.dumps(profile, indent=2))
    manifest = {"schema_version": 1, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "control_dt_s": u.step_dt, "python": platform.python_version(),
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "shards": [], "status": "collecting",
                "joint_names": robot.joint_names,
                "git_diff": subprocess.check_output(["git", "diff", "--stat"], text=True),
                "source_sha256": {}}
    import hashlib
    for source in [Path(__file__), Path(__file__).parents[1] / "fpm/depth_geometry.py"]:
        manifest["source_sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    if hiking:
        manifest["source_sha256"]["hiking_camera.py"] = hashlib.sha256(Path(hiking.__file__).read_bytes()).hexdigest()
        (args.output / "hiking_upstream_manifest.json").write_text(json.dumps(hiking.verify_source(), indent=2))
    if args.terrain_key or args.terrain != "plane":
        mesh = camera.meshes["/World/ground"]
        manifest["terrain_mesh_sha256"] = hashlib.sha256(
            mesh.points.numpy().tobytes() + mesh.indices.numpy().tobytes()).hexdigest()
        manifest["terrain_generator_seed"] = cfg.scene.terrain.terrain_generator.seed
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.output / "schema.json").write_text(json.dumps({
        "axes": "time, env, ...; maps are Y,X; quaternions WXYZ",
        "alignment": "state t before action t; terminated/truncated describe transition t to t+1",
        "depth": "raw clean optical Z depth; pixel centers u+.5,v+.5; valid mask requires finite 0<depth<=10m",
        "camera": ("FLU (X forward,Y left,Z up), pose in world; ground and tracked robot visual meshes"
                   if hiking else "FLU (X forward,Y left,Z up), pose in world; ground mesh only, no robot self-occlusion"),
        "hiking_observation": ("hiking_depth_history_normalized: original upstream delayed 8x18x32 depth history; "
                               "hiking_depth_normalized: current processed 18x32 image; delay is sampled per episode"
                               if hiking else None),
        "hiking_privileged": (["depth_ground_reference_m", "depth_robot_occluded", "depth_ground_hit"] if hiking else []),
        "map": "21x33, 0.05m, centered at torso position, torso yaw aligned; height=ground_z-torso_z",
        "policy_map": "-height_m-0.5, then original policy clipping. RSSM checkpoint enables reconstructed patches after warm-up, or immediately with cold start.",
        "privileged": ["height_m", "height_valid", "root_pos_w", "root_quat_wxyz", "map_pos_w",
                       "map_quat_wxyz", "camera_pos_w", "camera_quat_wxyz", "base_lin_vel_b", "base_ang_vel_b"],
        "visibility": "projected_valid is occupied nearest-cell projection, not exact visibility or temporal coverage",
        "missing_height": "NaN; use masks", "action": "raw network output; environment applies configured clipping",
        "state_source": "simulator ground truth; not a deployment state estimator",
        "reset": "per-env episode_id increments after done; no terminal next-state saved; global time never resets",
        "sample_valid": "Required for training/windows. False at episode_step=0 and on scanner/body pose disagreement; reset frame kinematics may be stale in headless WYS",
    }, indent=2))
    obs = env.get_observations()
    episodes = torch.zeros(args.num_envs, dtype=torch.int64, device=u.device)
    rows, shards = [], []
    max_ray_error, max_grid_error, max_k_error = 0., 0., 0.
    max_sensor_skew, max_sensor_state_skew = 0., 0.
    max_pose_error, max_valid_pose_error, invalid_samples = 0., 0., 0
    error_sum, error_sq, error_count, resets = 0., 0., 0, 0
    hiking_valid_streak = torch.zeros(args.num_envs, dtype=torch.long, device=u.device)
    t0 = time.monotonic()
    for step in range(args.steps):
        with torch.inference_mode():
            # Force reads at the current physics state before action t.
            if hiking:
                # Float32 timestamps can miss a nominal 0.02 s update period.
                # Sample these sensors once here per control step (50 Hz).
                for sensor in (camera, scanner, u.scene["depth_ground_reference"]):
                    sensor._is_outdated[:] = True
            cd, sd = camera.data, scanner.data
            max_sensor_skew = max(max_sensor_skew,
                                  (camera._timestamp_last_update - scanner._timestamp_last_update).abs().max().item())
            max_sensor_state_skew = max(max_sensor_state_skew,
                                        (camera._timestamp_last_update - camera._timestamp).abs().max().item(),
                                        (scanner._timestamp_last_update - scanner._timestamp).abs().max().item())
            depth = cd.output["distance_to_image_plane"][..., 0].clone()
            valid = torch.isfinite(depth) & (depth > 0) & (depth <= 10.)
            cam_q = cd.quat_w_world.clone()
            world = rotate(cam_q[:, None], backproject(depth, cd.intrinsic_matrices)) + cd.pos_w[:, None]
            ray_error = torch.linalg.vector_norm(world - camera.ray_hits_w, dim=-1)
            if valid.any():
                max_ray_error = max(max_ray_error, ray_error[valid.flatten(1)].max().item())
            # The original policy uses scanner.data poses, not articulation
            # cached body poses. Preserve the exact sensor frame for labels.
            torso_pos = sd.pos_w.clone()
            map_q = yaw_quaternion(sd.quat_w)
            pose_error = torch.linalg.vector_norm(torso_pos - robot.data.body_pos_w[:, torso_id], dim=-1)
            max_pose_error = max(max_pose_error, pose_error.max().item())
            # A forward() call alone does not refresh all PhysX body views after
            # autoreset in this installation. Keep raw diagnostic rows, but do
            # not expose these reset frames to training or temporal windows.
            sample_valid = (u.episode_length_buf > 0) & (pose_error < 1e-4)
            invalid_samples += int((~sample_valid).sum().item())
            if sample_valid.any():
                max_valid_pose_error = max(max_valid_pose_error, pose_error[sample_valid].max().item())
            local = rotate(inverse(map_q)[:, None], world - torso_pos[:, None])
            projected, occupied = rasterize(local, valid.flatten(1))
            hits = sd.ray_hits_w.clone()
            height_valid = torch.isfinite(hits).all(-1).reshape(args.num_envs, 21, 33)
            height = (hits[..., 2] - torso_pos[:, 2:3]).reshape(args.num_envs, 21, 33)
            height = torch.where(height_valid, height, torch.nan)
            hit_local = rotate(inverse(map_q)[:, None], hits - torso_pos[:, None])
            yy, xx = torch.meshgrid(torch.arange(21, device=u.device)*.05-.5,
                                    torch.arange(33, device=u.device)*.05-.8, indexing="ij")
            xy = torch.stack([xx, yy], -1).reshape(1, 693, 2)
            grid_err = (hit_local[..., :2] - xy).abs()
            if height_valid.any():
                max_grid_error = max(max_grid_error, grid_err[height_valid.flatten(1)].max().item())
            expected_k = depth.new_tensor(profile["sim_K_row_major"]).reshape(1, 3, 3)
            max_k_error = max(max_k_error, (cd.intrinsic_matrices - expected_k).abs().max().item())
            if hiking and (args.terrain_key == "flat" or (not args.terrain_key and args.terrain == "plane")):
                ground_depth = u.scene["depth_ground_reference"].data.output["distance_to_image_plane"][..., 0]
                ground_hit = valid & torch.isfinite(ground_depth) & ((depth - ground_depth).abs() < 1e-3)
                projected, occupied = rasterize(local, ground_hit.flatten(1))
            compare = occupied & height_valid & sample_valid[:, None, None]
            errors = (projected - height)[compare]
            error_sum += errors.abs().sum().item()
            error_sq += errors.square().sum().item()
            error_count += errors.numel()
            record = {
                "step": torch.full((args.num_envs,), step, device=u.device),
                "time_s": torch.full((args.num_envs,), step*u.step_dt, device=u.device),
                "episode_step": u.episode_length_buf.clone(), "episode_id": episodes.clone(),
                "sample_valid": sample_valid,
                "depth_episode_time_s": camera._timestamp_last_update.clone(),
                "map_episode_time_s": scanner._timestamp_last_update.clone(),
                "depth_m": depth, "depth_valid": valid, "intrinsics": cd.intrinsic_matrices.clone(),
                "camera_pos_w": cd.pos_w.clone(), "camera_quat_wxyz": cam_q,
                "map_pos_w": torso_pos, "map_quat_wxyz": map_q,
                "torso_pos_w": robot.data.body_pos_w[:, torso_id].clone(),
                "torso_quat_wxyz": robot.data.body_quat_w[:, torso_id].clone(),
                "grid_xy_error_m": torch.where(height_valid.flatten(1), grid_err.amax(-1), 0.).amax(-1),
                "height_m": height, "height_valid": height_valid,
                "projected_height_m": projected, "projected_valid": occupied,
                "root_pos_w": robot.data.root_pos_w.clone(), "root_quat_wxyz": robot.data.root_quat_w.clone(),
                "base_lin_vel_b": robot.data.root_lin_vel_b.clone(),
                "base_ang_vel_b": robot.data.root_ang_vel_b.clone(),
                "projected_gravity_b": robot.data.projected_gravity_b.clone(),
                "joint_pos": robot.data.joint_pos.clone(), "joint_vel": robot.data.joint_vel.clone(),
                "previous_action": u.action_manager.action.clone(),
                "velocity_command": u.command_manager.get_command("base_velocity").clone(),
                "terrain_level": getattr(u.scene.terrain, "terrain_levels", torch.full_like(episodes, -1)).clone(),
                "terrain_type": getattr(u.scene.terrain, "terrain_types", torch.full_like(episodes, -1)).clone(),
            }
            if hiking:
                record["hiking_depth_normalized"] = camera.data.output["distance_to_image_plane_noised"][..., 0].clone()
                record["hiking_depth_history_normalized"] = hiking_term(u, **hiking_params).clone()
                record["hiking_delay_frames"] = hiking_term._num_delayed_frames.clone()
                hiking_valid_streak = torch.where(sample_valid, hiking_valid_streak + 1, 0)
                record["hiking_history_valid"] = hiking_valid_streak >= 37
                reference = u.scene["depth_ground_reference"].data.output["distance_to_image_plane"][..., 0].clone()
                record["depth_ground_reference_m"] = reference
                record["depth_ground_hit"] = valid & torch.isfinite(reference) & ((depth - reference).abs() < 1e-3)
                record["depth_robot_occluded"] = valid & (~torch.isfinite(reference) | (depth < reference - 1e-3))
            policy_input = obs
            if reconstruction:
                policy_input, active, difference = reconstruction.replace(
                    obs, record, sd.quat_w, hiking_valid_streak, cold_start=args.rssm_cold_start,
                    min_x_index=10 if args.rssm_crop_rear else 0,
                )
                record["rssm_map_active"] = active
                if args.rssm_video and args.rssm_cold_start:
                    record["predicted_height_m"] = reconstruction.latest_height
                if args.rssm_crop_rear or reconstruction.latest_height.shape[-1] < 33:
                    record["rssm_crop_clipped_points"] = reconstruction.clipped_points
                if args.rssm_video and active[0]:
                    position = record["root_pos_w"][0].cpu().numpy()
                    if args.straight_stairs:
                        width = reconstruction.latest_height.shape[-1]
                        grid = video.grid.reshape(21, 33, 3)[:, -width:].reshape(-1, 3).to(sd.pos_w)
                        grid[:, 2] = reconstruction.latest_height[0].flatten()
                        world_grid = rotate(map_q[0], grid) + torso_pos[0]
                        shown = grid[:, 0] >= -.300001 if args.rssm_crop_rear else slice(None)
                        video.update_grid(world_grid[shown].cpu().numpy(), grid[shown, 2].cpu().numpy())
                        u.sim.set_camera_view(position + [-2.9, -1.35, 2.15], position + [.65, 0., -.5])
                    else:
                        u.sim.set_camera_view(position + [2.3, -3.1, 1.65], position + [.18, 0., -.18])
                    u.sim.render()
                    video.frame(u.render(), reconstruction.latest_height[0].cpu().numpy(),
                                step * u.step_dt, position[2])
                closed_loop_steps += int(active.sum())
                if difference is not None:
                    patch_difference += float(difference.sum())
            action = policy(policy_input)
            if reconstruction and not action.isfinite().all():
                raise RuntimeError("Nonfinite WYS action")
            record["action"] = action.clone()
            # Snapshot before step: simulator tensors may be modified in place.
            row = {k: v.cpu().numpy().copy() for k, v in record.items()}
            obs, reward, done, _ = env.step(action)
            if reconstruction:
                displacement = u.scene["robot"].data.root_pos_w[:, :2] - record["root_pos_w"][:, :2]
                distance += float(displacement[active & ~done.bool()].norm(dim=-1).sum())
                closed_loop_resets += int((active & done.bool()).sum())
            if args.record_reward:
                row["reward"] = reward.reshape(args.num_envs).cpu().numpy().copy()
            row["terminated"] = u.termination_manager.terminated.cpu().numpy().copy()
            row["truncated"] = u.termination_manager.time_outs.cpu().numpy().copy()
            row["done"] = done.cpu().numpy().copy()
            episodes += done.long()
            resets += int(done.sum().item())
            if hiking and done.any():
                hiking_term.reset(done.nonzero().flatten())
        rows.append(row)
        if step == 1:
            plot_example(args.output, row)
        if len(rows) >= args.shard_steps or step == args.steps-1:
            shards.append(save_shard(args.output, len(shards), rows))
            rows.clear()
            print(f"[DEPTH] {step+1}/{args.steps} steps saved", flush=True)
    report = {"steps": args.steps, "samples": args.steps*args.num_envs, "resets": resets,
              "ray_backprojection_max_error_m": max_ray_error,
              "map_grid_xy_max_error_m": max_grid_error, "intrinsics_max_error": max_k_error,
              "sensor_time_skew_max_s": max_sensor_skew,
              "sensor_state_skew_max_s": max_sensor_state_skew,
              "map_torso_position_max_error_m_all_rows": max_pose_error,
              "map_torso_position_max_error_m_valid_rows": max_valid_pose_error,
              "invalid_samples_excluded": invalid_samples,
              "valid_samples": args.steps*args.num_envs-invalid_samples,
              "nearest_grid_comparison_cells": error_count,
              "nearest_grid_mae_m": error_sum/error_count if error_count else None,
              "nearest_grid_rmse_m": (error_sq/error_count)**.5 if error_count else None,
              "elapsed_s": time.monotonic()-t0,
              "note": "nearest-cell error includes slope discretization and discontinuity errors; not learned model accuracy"}
    report["geometry_pass"] = (max_ray_error < 1e-3 and max_grid_error < 1e-3
                               and max_k_error < 1e-4 and error_count > 0
                               and max_sensor_skew < 1e-5 and max_sensor_state_skew < 1e-5
                               and max_valid_pose_error < 1e-4)
    if args.terrain_key == "flat" or (not args.terrain_key and args.terrain == "plane"):
        report["geometry_pass"] &= report["nearest_grid_mae_m"] is not None and report["nearest_grid_mae_m"] < 1e-3
    if reconstruction:
        if not closed_loop_steps:
            raise RuntimeError("No valid RSSM-controlled steps after warm-up")
        report["rssm_closed_loop"] = dict(
            environment_steps=closed_loop_steps, resets=closed_loop_resets,
            total_planar_distance_m=distance,
            mean_absolute_policy_observation_change=patch_difference / closed_loop_steps,
        )
    (args.output / "validation.json").write_text(json.dumps(report, indent=2))
    manifest.update(status="complete" if report["geometry_pass"] else "validation_failed", shards=shards)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.rssm_video:
        video.close()
    print(json.dumps(report, indent=2), flush=True)
    env.close()
    if not report["geometry_pass"]:
        raise RuntimeError("Geometry checks failed; see validation.json")


if __name__ == "__main__":
    main()
    # Existing WYS entrypoints omit Kit close due to a native teardown crash.
