import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=("jepa_h", "jepa_h_no_elev", "reconstructed_elev_only", "reference_elev_only", "hiking", "wys"), required=True)
parser.add_argument("--mask", type=int, choices=(0, 50), required=True)
parser.add_argument("--batch-per-terrain", type=int, default=100)
parser.add_argument("--distilled", type=Path, required=True)
parser.add_argument("--hiking-model", type=Path)
parser.add_argument("--hiking-urdf", type=Path)
parser.add_argument("--teacher", type=Path, help="Override the teacher checkpoint path in the run configuration.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--episodes-per-terrain", type=int, default=1000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.method == "hiking" and (args.hiking_model is None or args.hiking_urdf is None):
    parser.error("--hiking-model and --hiking-urdf are required for Hiking evaluation")
if args.method in ("wys", "reference_elev_only") and args.mask:
    parser.error("Use --mask 0 for camera-independent policies")
if (args.batch_per_terrain <= 0 or args.batch_per_terrain % 4
        or args.episodes_per_terrain <= 0 or args.episodes_per_terrain % args.batch_per_terrain):
    parser.error("Use a positive batch divisible by four and an episode count divisible by the batch")

app = AppLauncher(args).app

import torch
import fpm
from isaaclab_tasks.utils import load_cfg_from_registry
from common import make_env_and_policy
from hiking_onnx import make_hiking_policy
from fpm.foothold_policy import WYSPatchStudent
from fpm.terrains import TRAINING_TERRAINS_CFG
from fpm.terrains.hf_terrains import platform_course
from jepa_elevation import wmp_data
import traversal

out = args.output
out.mkdir(parents=True, exist_ok=True)
student_dir = args.distilled
hiking_dir = args.hiking_model
config = json.loads((student_dir / "config.json").read_text())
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
traversal.configure_traversal(cfg)
generator.horizontal_scale = 0.05

trials = args.episodes_per_terrain
all_visible = wmp_data.mask_random_half(
    torch.ones((trials * len(keys), 1, 1, 18, 32), dtype=torch.bool),
    generator=torch.Generator().manual_seed(611),
) if args.mask else torch.ones((trials * len(keys), 1, 1, 18, 32), dtype=torch.bool)
assert ((~all_visible).sum(dim=(-2, -1)) == args.mask * 576 // 100).all()
mask_hash = hashlib.sha256(all_visible.numpy().tobytes()).hexdigest()
visible = all_visible[:cfg.scene.num_envs].to(args.device)

def shared_mask(depth, **kwargs):
    assert depth.shape == visible.shape
    return visible

wmp_data.mask_random_half = shared_mask
checkpoint = str(args.teacher) if args.teacher else config["teacher"]
if args.method == "hiking":
    env, policy, _ = make_hiking_policy(task, cfg, hiking_dir, args.device, evaluation_occlusion=args.mask, urdf_path=args.hiking_urdf)
    checkpoint = str(hiking_dir / "exported/actor.onnx")
elif args.method == "wys":
    env, policy, _ = make_env_and_policy(task, cfg, agent, checkpoint, args.device)
else:
    env, _, _ = make_env_and_policy(
        task, cfg, agent, checkpoint, args.device, elev_checkpoint=str(student_dir / f"reconstructor_{config['iterations']}.pt"),
        distillation=True, gated_fpm=True, wys_patches=True, full_height=config["full_height"],
    )
    env.evaluation_occlusion = args.mask
    env.evaluation_depth_outage = args.method in ("reconstructed_elev_only", "reference_elev_only")
    env.evaluation_reference_height = args.method == "reference_elev_only"
    env.evaluation_height_outage = args.method == "jepa_h_no_elev"
    checkpoint = str(student_dir / f"student_{config['iterations']}.pt")
    student = WYSPatchStudent(
        env.get_observations(), {"policy": ["student"], "critic": ["critic"]}, env.num_actions,
        actor_hidden_dims=[512, 256, 128], full_height=config["full_height"],
    ).to(env.device)
    student.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    student.eval()
    def policy(obs):
        if env.evaluation_depth_outage:
            assert not obs["student"][:, :576].any().item()
        if env.evaluation_height_outage:
            assert torch.isnan(obs["student"][:, 675:]).all().item()
        return student.act_inference(obs)

raw = env.unwrapped
indexed_terrain = raw.scene.terrain
env_ids = torch.arange(raw.num_envs, device=raw.device)
columns = env_ids % len(keys)
records = []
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
                obs, _, _, _ = env.step(policy(obs))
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
    report = dict(method=args.method, occlusion_percent=args.mask, mask_sha256=mask_hash,
                  checkpoint=checkpoint, horizontal_scale_m=generator.horizontal_scale, terrain_seed=generator.seed, difficulty_range=[0.15, 0.55], difficulty_rows=4,
                  max_forward_m_s=0.60, max_yaw_rad_s=1.0, deadline_s=15, goal_radius_m=0.4,
                  start_x_m=dict(zip(keys, traversal.STARTS)), goal_x_m=dict(zip(keys, traversal.GOALS)),
                  terrains=terrains, episode_status=records)
    path = out / f"{args.method}_{args.mask}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
finally:
    env.close()
    app.close()
