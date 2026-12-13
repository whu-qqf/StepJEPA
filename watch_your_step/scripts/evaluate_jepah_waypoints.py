import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=("jepa_h", "jepa_h_no_elev", "reconstructed_elev_only", "reference_elev_only", "hiking", "more", "wys"), required=True)
parser.add_argument("--mask", type=int, choices=(0, 25, 50, 75), required=True)
parser.add_argument("--batch-per-terrain", type=int, default=100)
parser.add_argument("--distilled", type=Path, required=True)
parser.add_argument("--more-root", type=Path)
parser.add_argument("--hiking-model", type=Path)
parser.add_argument("--hiking-urdf", type=Path)
parser.add_argument("--teacher", type=Path, help="Override the teacher checkpoint path in the run configuration.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--episodes-per-terrain", type=int, default=1000)
parser.add_argument("--blackout", type=int, choices=(10, 25, 50))
parser.add_argument("--diagnostics", choices=("events", "clean"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.method == "hiking" and (args.hiking_model is None or args.hiking_urdf is None):
    parser.error("--hiking-model and --hiking-urdf are required for Hiking evaluation")
if args.method == "more" and (args.more_root is None or args.blackout):
    parser.error("MoRE requires --more-root and supports sustained strip masking")
if args.method == "wys" and args.mask:
    parser.error("Use --mask 0 for camera-independent policies")
if (args.batch_per_terrain <= 0 or args.batch_per_terrain % 4
        or args.episodes_per_terrain <= 0 or args.episodes_per_terrain % args.batch_per_terrain):
    parser.error("Use a positive batch divisible by four and an episode count divisible by the batch")

if args.blackout and args.mask:
    parser.error("Run blackout with --mask 0")
if args.diagnostics and (args.method != "jepa_h" or args.mask or (args.blackout and args.diagnostics == "events")):
    parser.error("Diagnostics requires jepa_h with --mask 0")
app = AppLauncher(args).app

import torch
import numpy as np
import fpm
from isaaclab_tasks.utils import load_cfg_from_registry
from common import make_env_and_policy
from hiking_onnx import make_hiking_policy
from fpm.foothold_policy import WYSPatchStudent
from fpm.terrains import TRAINING_TERRAINS_CFG
from fpm.terrains.hf_terrains import platform_course
from jepa_elevation import wmp_data
from jepa_elevation.wys_map_input import foothold_observation
import traversal

out = args.output
out.mkdir(parents=True, exist_ok=True)
student_dir = args.distilled
hiking_dir = args.hiking_model
config = json.loads((student_dir / "config.json").read_text())
gate_mode = config.get("gate_mode", "softmax")
visual_frames = config.get("visual_frames", 1)
student_mode = config.get("student_mode", "gated")
keys = config["terrains"]
task = "FPM-G1-Play-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
cfg.seed = 611
generator = deepcopy(cfg.scene.terrain.terrain_generator)
generator.sub_terrains = {key: generator.sub_terrains[key] for key in keys[:-1]}
tile = deepcopy(TRAINING_TERRAINS_CFG.sub_terrains["stepping_stones"])
tile.function = platform_course
tile.platform_width = 0.0
generator.sub_terrains[keys[-1]] = tile
generator.num_cols = len(keys)
for terrain in generator.sub_terrains.values():
    terrain.proportion = 1 / len(keys)
cfg.scene.terrain.terrain_generator = generator
cfg.scene.num_envs = args.batch_per_terrain * len(keys)
traversal.STARTS = (*traversal.STARTS[:5], -2.90)
traversal.GOALS = (*traversal.GOALS[:5], 2.90)
# Set the root height from the nominal sole collision geometry of each asset.
# Hiking's articulation root is torso_link, 44 mm above its pelvis at reset.
# At zero waist angles, the sole is 0.780 + 0.044 m below that root.
# MoRE's zero-angle sole is 0.792 m below its pelvis.
root_height_m = {"hiking": 0.824, "more": 0.792}.get(args.method, cfg.scene.robot.init_state.pos[2])
traversal.configure_traversal(cfg, root_height_m=root_height_m, sample_footprint=True)
generator.horizontal_scale = 0.05

trials = args.episodes_per_terrain
all_visible = wmp_data.mask_random_half(
    torch.ones((trials * len(keys), 1, 1, 18, 32), dtype=torch.bool),
    generator=torch.Generator().manual_seed(611), percent=50 if args.diagnostics == "events" else args.mask,
) if args.mask or args.diagnostics == "events" else torch.ones((trials * len(keys), 1, 1, 18, 32), dtype=torch.bool)
# Pixel counts can differ by strip orientation when the rounded height differs.
mask_hash = hashlib.sha256(all_visible.numpy().tobytes()).hexdigest()
visible = all_visible[:cfg.scene.num_envs].to(args.device)

def shared_mask(depth, **kwargs):
    assert depth.shape == visible.shape
    return visible

wmp_data.mask_random_half = shared_mask
checkpoint = str(args.teacher) if args.teacher else config["teacher"]
if args.method == "hiking":
    env, policy, _ = make_hiking_policy(task, cfg, hiking_dir, args.device, evaluation_occlusion=0, urdf_path=args.hiking_urdf)
    checkpoint = str(hiking_dir / "exported/actor.onnx")
elif args.method == "more":
    from more_policy import make_more_policy

    env, policy, checkpoint = make_more_policy(task, cfg, args.more_root.resolve(), args.device, visible)
elif args.method == "wys":
    env, policy, _ = make_env_and_policy(task, cfg, agent, checkpoint, args.device)
else:
    reconstructor = None if student_mode == "depth8_only" else str(student_dir / f"reconstructor_{config['iterations']}.pt")
    env, _, _ = make_env_and_policy(
        task, cfg, agent, checkpoint, args.device, elev_checkpoint=reconstructor,
        distillation=True, gated_fpm=True, wys_patches=True, full_height=config["full_height"], visual_frames=visual_frames, student_mode=student_mode,
    )
    env.evaluation_occlusion = args.mask if args.mask == 50 else 0
    env.evaluation_depth_outage = args.method in ("reconstructed_elev_only", "reference_elev_only")
    env.evaluation_reference_height = args.method == "reference_elev_only"
    env.evaluation_height_outage = args.method == "jepa_h_no_elev"
    checkpoint = str(student_dir / f"student_{config['iterations']}.pt")
    student = WYSPatchStudent(
        env.get_observations(), {"policy": ["student"], "critic": ["critic"]}, env.num_actions,
        actor_hidden_dims=[512, 256, 128], full_height=config["full_height"], gate_mode=gate_mode, visual_frames=visual_frames, student_mode=student_mode,
    ).to(env.device)
    student.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    student.eval()
    def policy(obs):
        if env.evaluation_depth_outage:
            assert not obs["student"][:, :student.visual_cells].any().item()
        if env.evaluation_height_outage:
            assert torch.isnan(obs["student"][:, student.visual_cells + 99:]).all().item()
        return student.act_inference(obs)

raw = env.unwrapped
indexed_terrain = raw.scene.terrain
env_ids = torch.arange(raw.num_envs, device=raw.device)
columns = env_ids % len(keys)
def depth_filter(depth, age):
    if args.blackout:
        sample_steps = age[:, None] - torch.arange(35, -1, -5, device=age.device)
        missing = (sample_steps >= 150) & (sample_steps < 150 + args.blackout)
        return depth.masked_fill(missing[..., None, None], 0)
    if args.diagnostics == "events":
        masked = (age >= 150) & (age < 350)
        return depth.masked_fill(masked[:, None, None, None] & ~visible[:, 0], 0)
    return depth.masked_fill(~visible[:, 0], 0)


if args.method == "hiking":
    policy.evaluation_depth_filter = depth_filter
elif args.method not in ("wys", "more") and (args.diagnostics or args.blackout or args.mask in (25, 75)):
    env.evaluation_depth_filter = depth_filter

records = []
diagnostic_rows = []
snapshots = {}
if args.diagnostics:
    env.record_evaluation_geometry = True
    logits = []
    student.gate.register_forward_hook(lambda _module, _inputs, output: logits.append(output))
    diagnostic_ids = torch.where(columns >= 4)[0]
    if args.diagnostics == "events":
        diagnostic_ids = diagnostic_ids[(diagnostic_ids // len(keys)) % 4 == 2]


def record_diagnostics(obs, status, offset):
    selected = obs["student"]
    depth_end = student.visual_cells
    patch_start = depth_end + 99
    patch_end = patch_start + 102
    depth_outage = (env.age >= 350) & (env.age < 450) & (args.diagnostics == "events")
    selected[:, :depth_end].masked_fill_(depth_outage[:, None], 0)
    action = policy(obs)
    depth = selected[:, :depth_end]
    depth_ok = depth.ne(0).any(1)
    coverage = selected[:, patch_start:patch_end].reshape(-1, 2, 51)[..., 2:].isfinite().float().mean((1, 2))
    if gate_mode == "sigmoid":
        depth_ok = depth_ok & depth.isfinite().all(1)
    if config["full_height"]:
        coverage = torch.maximum(coverage, selected[:, patch_end:].isfinite().float().mean(1))
    available = torch.stack((depth_ok.float(), coverage), dim=1)
    scores = logits.pop()
    if gate_mode == "sigmoid":
        weights = torch.sigmoid(scores) * available
    else:
        weighted = scores + available.clamp_min(torch.finfo(scores.dtype).tiny).log()
        weights = weighted.masked_fill(available == 0, torch.finfo(scores.dtype).min).softmax(-1) * (available > 0)
    scanner = raw.scene["height_scanner"].data
    target = (scanner.ray_hits_w[..., 2] - scanner.pos_w[:, 2:3]).reshape(-1, 21, 33)[..., -23:]
    height, feet, local = env.evaluation_geometry
    error = (height - target).abs().masked_fill(~target.isfinite(), torch.nan)
    query = foothold_observation(error, feet, local, mask_outside=True)
    patch_error = (-query.reshape(-1, 2, 51)[..., 2:] - 0.5).reshape(-1, 2, 7, 7)
    robot = raw.scene["robot"].data
    indices = diagnostic_ids[status[diagnostic_ids] == 0]
    strip_active = (env.age >= 150) & (env.age < 350) & (args.diagnostics == "events")
    event = torch.where(depth_outage, 2, strip_active.long())
    if args.blackout:
        event = 3 * ((env.age >= 150) & (env.age < 150 + args.blackout)).long()
    metrics = torch.column_stack((
        columns, env_ids + offset * len(keys), env.age * raw.step_dt,
        weights, available, robot.root_lin_vel_b[:, 0],
        (-robot.projected_gravity_b[:, 2]).clamp(-1, 1).acos(),
        event,
        error.flatten(1).nanmean(1), patch_error.flatten(1).nanmean(1),
        patch_error[:, :, 2:5, 2:5].flatten(1).nanmean(1),
    ))
    diagnostic_rows.append(metrics[indices].cpu().numpy())
    for step in (125, 250, 375):
        for index in indices[env.age[indices] == step].tolist():
            snapshots[f"{index + offset * len(keys)}_{step}"] = torch.stack((height[index], target[index])).cpu().numpy()
    return action

try:
    with torch.inference_mode():
        for offset in range(0, trials, args.batch_per_terrain):
            # Restore the sampled mask for Hiking's captured tensor and the student wrapper.
            visible.copy_(all_visible[offset * len(keys):(offset + args.batch_per_terrain) * len(keys)])
            levels = (env_ids // len(keys) + offset) % 4
            indexed_terrain.terrain_types[:] = columns
            indexed_terrain.terrain_levels[:] = levels
            indexed_terrain.env_origins[:] = indexed_terrain.terrain_origins[levels, columns]
            raw.seed(611 + offset)
            obs, _ = env.reset()
            status = torch.zeros_like(env_ids)
            for _ in range(raw.max_episode_length + 2):
                obs, _, _, _ = env.step(record_diagnostics(obs, status, offset) if args.diagnostics else policy(obs))
                manager = raw.termination_manager
                fall = manager.get_term("bad_orientation") | manager.get_term("nan_state")
                goal = manager.get_term("route_goal")
                timeout = manager.get_term("time_out")
                current = torch.where(fall, 2, torch.where(goal, 1, torch.where(timeout, 3, 0)))
                status = torch.where(status == 0, current, status)
                if (status != 0).all():
                    break
            assert (status != 0).all(), "Unfinished first episodes"
            records.extend(status.cpu().tolist())
            print(f"Completed {offset + args.batch_per_terrain}/{trials} per terrain", flush=True)
    terrains = {}
    for index, key in enumerate(keys):
        subset = records[index::len(keys)]
        assert len(subset) == trials
        terrains[key] = dict(success=subset.count(1), fall=subset.count(2), timeout=subset.count(3), total=len(subset))
    report = dict(method=args.method, root_height_m=root_height_m, spawn_samples_footprint=True, occlusion_percent=args.mask, mask_sha256=mask_hash,
                  checkpoint=checkpoint, horizontal_scale_m=generator.horizontal_scale, terrain_seed=generator.seed, difficulty_range=[0.15, 0.55], difficulty_rows=4,
                  max_forward_m_s=0.60, max_yaw_rad_s=1.0, deadline_s=15, goal_radius_m=0.4,
                  start_x_m=dict(zip(keys, traversal.STARTS)), goal_x_m=dict(zip(keys, traversal.GOALS)),
                  terrains=terrains, episode_status=records)
    report["masked_pixels"] = torch.unique((~all_visible).sum(dim=(-2, -1))).tolist()
    report["blackout_steps"] = args.blackout
    report["blackout_start_step"] = 150 if args.blackout else None
    suffix = f"_blackout{args.blackout}" if args.blackout else f"_diagnostics_{args.diagnostics}" if args.diagnostics else ""
    if args.diagnostics:
        np.savetxt(out / ("gate_and_mae.csv" if args.diagnostics == "events" else f"blackout{args.blackout}_gate_and_mae.csv" if args.blackout else "clean_mae.csv"), np.concatenate(diagnostic_rows), delimiter=",",
                   header="terrain,trial,t,w_d,w_h,r_d,r_h,v_x,tilt,event,map_mae_m,patch7_mae_m,patch3_mae_m", comments="")
        if args.diagnostics == "events":
            np.savez_compressed(out / "maps.npz", **snapshots)
    path = out / f"{args.method}_{args.mask}{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
finally:
    env.close()
    app.close()
