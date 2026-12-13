"""Distill frozen WYS actions on student rollouts with online elevation maps."""
import argparse
from copy import deepcopy
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher", required=True)
parser.add_argument("--reconstructor")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--iterations", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--gated-fpm", action="store_true")
parser.add_argument("--gate-mode", choices=("softmax", "sigmoid"), default="softmax")
parser.add_argument("--visual-frames", type=int, choices=(1, 8), default=1)
parser.add_argument("--student-mode", choices=("gated", "depth8_only", "elev_only", "dual_concat8"), default="gated")
parser.add_argument("--adaptive-takeover", action="store_true")
parser.add_argument("--initialize-student", type=Path)
parser.add_argument("--finetune-reconstructor", action="store_true")
parser.add_argument("--terrain-takeover", action="store_true")
parser.add_argument("--resume-terrain-course", action="store_true")
parser.add_argument("--full-height", action="store_true")
parser.add_argument("--teacher-decay-rounds", type=int, help="Linearly reduce terrain takeover to zero over this many rounds.")
parser.add_argument("--risk-takeover", action="store_true", help="Use persistent two-threshold teacher intervention.")
parser.add_argument("--risk-enter", type=float, default=0.7)
parser.add_argument("--risk-release", type=float, default=0.35)
parser.add_argument("--risk-hold-steps", type=int, default=8)
parser.add_argument("--risk-release-steps", type=int, default=4)
parser.add_argument("--risk-student-fraction", type=float, default=0.2)
parser.add_argument("--modality-dropout", type=float, default=0.0)
args = parser.parse_args()
if args.student_mode != "gated":
    args.gated_fpm = True
    args.visual_frames = 8
if args.student_mode == "depth8_only" and (args.reconstructor or args.finetune_reconstructor):
    parser.error("depth8_only does not use a reconstructor")
if args.student_mode != "gated" and args.full_height:
    parser.error("--full-height requires the gated student mode")
if args.student_mode in ("elev_only", "dual_concat8") and not args.reconstructor:
    parser.error(f"--reconstructor is required for {args.student_mode}")
if args.student_mode == "gated" and not args.reconstructor:
    parser.error("--reconstructor is required for gated training")
if args.risk_takeover:
    if not args.terrain_takeover or args.teacher_decay_rounds is not None or args.resume_terrain_course:
        parser.error("--risk-takeover requires --terrain-takeover and a fresh schedule without --teacher-decay-rounds")
    if not (0 <= args.risk_release < args.risk_enter < float("inf")):
        parser.error("Require 0 <= --risk-release < --risk-enter < infinity")
    if min(args.risk_hold_steps, args.risk_release_steps) < 1 or not 0 <= args.risk_student_fraction <= 1:
        parser.error("Require positive hold/release steps and a student fraction between zero and one")

if args.teacher_decay_rounds is not None and (not args.terrain_takeover or args.teacher_decay_rounds < 1):
    parser.error("--teacher-decay-rounds requires --terrain-takeover and a positive value")
if args.full_height and not args.gated_fpm:
    parser.error("--full-height requires --gated-fpm")
if args.resume_terrain_course and not (args.terrain_takeover and args.initialize_student and args.finetune_reconstructor):
    parser.error("--resume-terrain-course requires both checkpoints and terrain takeover")
if args.terrain_takeover and not (args.gated_fpm and args.adaptive_takeover):
    parser.error("--terrain-takeover requires --gated-fpm and --adaptive-takeover")
if args.finetune_reconstructor and not args.gated_fpm:
    parser.error("--finetune-reconstructor requires --gated-fpm")
app = AppLauncher(args).app

import json
import torch
from isaaclab_tasks.utils import load_cfg_from_registry
from common import make_env_and_policy
from fpm.local_map_policy import VisualLocalMapActorCritic
from fpm.foothold_policy import WYSPatchStudent
from fpm.teacher_takeover import TeacherTakeover

task = "FPM-G1-Play-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
cfg.seed = 411
cfg.scene.num_envs = args.num_envs
generator = deepcopy(cfg.scene.terrain.terrain_generator)
terrain_keys = ("pyramid_stairs", "pyramid_stairs_inv", "hf_pyramid_slope", "hf_pyramid_slope_inv", "pit")
generator.sub_terrains = {key: generator.sub_terrains[key] for key in terrain_keys}
if args.terrain_takeover:
    import traversal
    from fpm.terrains import TRAINING_TERRAINS_CFG
    from fpm.terrains.hf_terrains import platform_course

    stone_tile = deepcopy(TRAINING_TERRAINS_CFG.sub_terrains["stepping_stones"])
    stone_tile.function = platform_course
    stone_tile.platform_width = 0.0
    generator.sub_terrains["sparse_footholds"] = stone_tile
    terrain_keys += ("sparse_footholds",)
    generator.horizontal_scale = 0.05
    terrain_names = dict(enumerate(terrain_keys))

generator.num_cols = len(terrain_keys)
for tile in generator.sub_terrains.values():
    tile.proportion = 1 / len(terrain_keys)
cfg.scene.terrain.terrain_generator = generator
# Sample moving commands during collection.
cfg.commands.base_velocity.ranges.lin_vel_x = (0.2, 0.8)
cfg.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
cfg.commands.base_velocity.ranges.ang_vel_z = (-0.3, 0.3)
cfg.commands.base_velocity.resampling_time_range = (4.0, 8.0)
if args.terrain_takeover:
    traversal.STARTS = (*traversal.STARTS[:5], -2.90)
    traversal.GOALS = (*traversal.GOALS[:5], 2.90)
    traversal.configure_traversal(cfg)
    generator.seed = cfg.seed
    cfg.curriculum.terrain_levels = None

initial_takeover = [0., .2, 0., 0., .7, .9] if args.initialize_student else [1.] * len(terrain_keys)
start_iteration = 1
prior_history, prior_checks = [], []
if args.resume_terrain_course:
    prior_dir = args.initialize_student.parent
    completed = int(args.initialize_student.stem.removeprefix("student_"))
    if Path(args.reconstructor).resolve() != (prior_dir / f"reconstructor_{completed}.pt").resolve():
        parser.error("Use student and reconstructor checkpoints from the same iteration")
    if not 0 < completed < args.iterations:
        parser.error("Checkpoint iteration must precede the target iteration")
    start_iteration = completed + 1
    prior_history = json.loads((prior_dir / "history.json").read_text())[:completed]
    prior_checks = [row for row in json.loads((prior_dir / "takeover_checks.json").read_text())
                    if row["iteration"] <= completed]
    fractions = prior_checks[-1]["next_teacher_fraction"] if prior_checks else prior_history[-1]["teacher_fraction"]
    initial_takeover = [fractions[key] for key in terrain_keys]

args.output.mkdir(parents=True, exist_ok=False)
(args.output / "config.json").write_text(json.dumps({
    "teacher": str(Path(args.teacher).resolve()), "reconstructor": str(Path(args.reconstructor).resolve()) if args.reconstructor else None,
    "terrains": terrain_keys, "num_envs": args.num_envs, "iterations": args.iterations,
    "seed": cfg.seed, "gated_fpm": args.gated_fpm, "gate_mode": args.gate_mode, "visual_frames": args.visual_frames,
    "depth_history_frames": 8, "student_mode": args.student_mode, "modality_dropout": args.modality_dropout,
    "finetune_reconstructor": args.finetune_reconstructor,
    "start_iteration": start_iteration,
    "teacher_decay_rounds": args.teacher_decay_rounds,
    "risk_takeover": dict(enter=args.risk_enter, release=args.risk_release, hold_steps=args.risk_hold_steps,
                          release_steps=args.risk_release_steps, student_fraction=args.risk_student_fraction,
                          tilt_weight=2.0) if args.risk_takeover else None,
    "full_height": args.full_height,
    "student_architecture": "wys_patches" if args.gated_fpm else "visual_local_map",
    "terrain_takeover": dict(every=50, minimum_success=.90, consecutive_passes=2,
                             decrement=.10, initial=dict(zip(terrain_keys, initial_takeover)))
    if args.terrain_takeover else None,
    "initialize_student": str(args.initialize_student) if args.initialize_student else None,
    "takeover": dict(interval=20, steps=200, survival_min=.90, velocity_error_max=.35,
                     consecutive_passes=2, decrement=.10, initial=.50) if args.adaptive_takeover else None,
}, indent=2))
env, teacher, _ = make_env_and_policy(
    task, cfg, agent, args.teacher, args.device, elev_checkpoint=args.reconstructor, distillation=True, gated_fpm=args.gated_fpm, wys_patches=args.gated_fpm, full_height=args.full_height, visual_frames=args.visual_frames, student_mode=args.student_mode,
)
try:
    obs = env.get_observations()
    student_class = WYSPatchStudent if args.gated_fpm else VisualLocalMapActorCritic
    student_options = {"full_height": True} if args.full_height else {}
    if args.gated_fpm:
        student_options.update(gate_mode=args.gate_mode, visual_frames=args.visual_frames,
                               student_mode=args.student_mode, modality_dropout=args.modality_dropout)
    student = student_class(obs, {"policy": ["student"], "critic": ["critic"]},
                                        env.num_actions, actor_hidden_dims=[512, 256, 128], **student_options).to(env.device)
    added_encoder = False
    if args.initialize_student:
        saved_student = torch.load(args.initialize_student, map_location="cpu", weights_only=True)
        weights = saved_student["model"]
        if args.full_height and not any(key.startswith("full_height_encoder.") for key in weights):
            weights = {**weights, **{
                key: value for key, value in student.state_dict().items()
                if key.startswith("full_height_encoder.")
            }}
            added_encoder = True
        student.load_state_dict(weights)
    if added_encoder and args.terrain_takeover:
        optimizer = torch.optim.Adam(
            (parameter for name, parameter in student.named_parameters()
             if not name.startswith("full_height_encoder.")), lr=3e-4)
        optimizer.load_state_dict(saved_student["optimizer"])
        optimizer.add_param_group({"params": student.full_height_encoder.parameters()})
    else:
        optimizer = torch.optim.Adam(student.parameters(), lr=3e-4)
        if args.terrain_takeover and args.initialize_student:
            groups = saved_student["optimizer"]["param_groups"]
            if args.full_height and len(groups) == 2:
                encoder_params = list(student.full_height_encoder.parameters())
                base_params = [parameter for name, parameter in student.named_parameters()
                               if not name.startswith("full_height_encoder.")]
                optimizer = torch.optim.Adam([{"params": base_params}, {"params": encoder_params}], lr=3e-4)
            optimizer.load_state_dict(saved_student["optimizer"])
    if args.finetune_reconstructor:
        reconstructor = env.reconstruction.model
        reconstructor.requires_grad_(True)
        reconstruction_optimizer = torch.optim.Adam(reconstructor.parameters(), lr=1e-5)
        env.height_targets = []
        obs, _ = env.reset()
        saved_reconstruction = torch.load(args.reconstructor, map_location="cpu", weights_only=True)
        reconstruction_config = saved_reconstruction["config"]
        if args.terrain_takeover and "optimizer" in saved_reconstruction:
            reconstruction_optimizer.load_state_dict(saved_reconstruction["optimizer"])
    history = prior_history
    beta, passes = .50, 0
    checks = prior_checks
    if args.terrain_takeover:
        terrain = env.unwrapped.scene.terrain
        terrain_beta = torch.tensor(initial_takeover, device=env.device)
        terrain_passes = [0] * len(terrain_names)
        for check in prior_checks:
            for index, key in enumerate(terrain_keys):
                passed = min(check["success_clean"][key], check["success_occluded"][key]) >= .9
                terrain_passes[index] = (terrain_passes[index] + 1) % 2 if passed else 0
        env.evaluation_occlusion = 0
        teacher_report = args.output / "teacher_routes.json"
        traversal.evaluate_traversal(env, teacher, terrain_names, teacher_report)
        env.evaluation_occlusion = None
        obs, _ = env.reset()
    intervention = None
    if args.risk_takeover:
        intervention = TeacherTakeover(
            env.num_envs, env.device, enter=args.risk_enter, release=args.risk_release,
            hold_steps=args.risk_hold_steps, release_steps=args.risk_release_steps,
            student_fraction=args.risk_student_fraction,
        )
    for iteration in range(start_iteration, args.iterations + 1):
        if args.teacher_decay_rounds is not None:
            remaining = max(0.0, 1.0 - (iteration - start_iteration) / args.teacher_decay_rounds)
            terrain_beta.copy_(terrain_beta.new_tensor(initial_takeover) * remaining)
        if not args.adaptive_takeover:
            beta = max(0.0, 1.0 - (iteration - 1) / max(1, args.iterations // 2))
        examples, labels = [], []
        resets = 0
        reconstruction_samples = []
        if intervention is not None:
            # Columns count total steps, teacher steps, starts, completed spans and span lengths.
            takeover_counts = torch.zeros((len(terrain_keys), 5), device=env.device, dtype=torch.long)
        with torch.no_grad():
            for step in range(24):
                target = teacher(obs)
                prediction = student.act_inference(obs)
                if intervention is None:
                    takeover = terrain_beta[terrain.terrain_types, None] if args.terrain_takeover else beta
                    use_teacher = torch.rand((env.num_envs, 1), device=env.device) < takeover
                else:
                    columns = terrain.terrain_types.clone()
                    action_gap = (target - prediction).square().mean(dim=1).sqrt()
                    gravity = env.unwrapped.scene["robot"].data.projected_gravity_b
                    tilt = (-gravity[:, 2]).clamp(-1, 1).acos()
                    risk = torch.maximum(action_gap, 2 * tilt)
                    risk = torch.where(risk.isfinite(), risk, float("inf"))
                    executing, started, duration = intervention.select(risk)
                    use_teacher = executing[:, None]
                examples.append(obs["student"].clone())
                labels.append(target.clone())
                obs, _, done, _ = env.step(torch.where(use_teacher, target, prediction))
                resets += int(done.sum())
                if intervention is not None:
                    ended = done.reshape(-1).bool()
                    duration += torch.where(ended, intervention.duration, 0)
                    counts = torch.stack((torch.ones_like(duration), executing, started, duration > 0, duration), dim=1)
                    takeover_counts.index_add_(0, columns, counts)
                    intervention.reset(ended)
                if args.finetune_reconstructor and step % 4 == 3:
                    depth, state, height, ready = env.reconstruction_sample
                    indices = torch.randperm(env.num_envs, device=env.device)[:64]
                    indices = indices[ready[indices] & height[indices].isfinite().flatten(1).any(1)]
                    reconstruction_samples.append((depth[indices], state[indices], height[indices]))
        inputs, targets = torch.cat(examples), torch.cat(labels)
        loss_sum = torch.zeros((), device=env.device)
        batches = torch.randperm(len(inputs), device=env.device).split(512)
        for ids in batches:
            loss = (student.act_inference({"student": inputs[ids]}) - targets[ids]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
        row = dict(iteration=iteration, teacher_fraction=beta, action_mse=float(loss_sum / len(batches)), resets=resets)
        if args.terrain_takeover:
            row["teacher_fraction"] = dict(zip(terrain_keys, terrain_beta.tolist()))
        if intervention is not None:
            row["teacher_fraction"] = {}
            row["interventions"] = {}
            for key, (steps, teacher_steps, starts, completed, duration) in zip(terrain_keys, takeover_counts.tolist()):
                row["teacher_fraction"][key] = teacher_steps / max(steps, 1)
                row["interventions"][key] = dict(
                    teacher_steps=teacher_steps, rollout_steps=steps, starts=starts, completed=completed,
                    completed_duration_steps=duration, mean_duration_steps=duration / completed if completed else None,
                )
        if reconstruction_samples:
            depth, state, height = (torch.cat(values) for values in zip(*reconstruction_samples))
            if len(depth):
                reconstructor.train()
                absolute_errors = []
                for indices in torch.randperm(len(depth), device=env.device).split(32):
                    target = height[indices]
                    valid = target.isfinite()
                    batch = dict(height_sequence=target, valid_sequence=valid,
                                 height=target[:, -1], valid=valid[:, -1])
                    prediction = reconstructor(depth[indices], state[indices], all_heights=True)
                    loss, _ = reconstructor.loss(prediction, batch, align_all_steps=True)
                    reconstruction_optimizer.zero_grad(set_to_none=True)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite reconstruction loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(reconstructor.parameters(), 1.0, error_if_nonfinite=True)
                    reconstruction_optimizer.step()
                    absolute_errors.append((prediction["height_sequence"].detach() - target)[valid].abs())
                reconstructor.eval()
                row.update(reconstruction_windows=len(depth),
                           reconstruction_mae_cm=float(torch.cat(absolute_errors).mean() * 100))
        history.append(row)
        print(row, flush=True)
        if args.terrain_takeover and (iteration % 50 == 0 or iteration == args.iterations):
            student.eval()
            route_rates = []
            for occlusion in (0, 50):
                env.evaluation_occlusion = occlusion
                report = args.output / f"routes_{iteration}_{occlusion}.json"
                traversal.evaluate_traversal(env, student.act_inference, terrain_names, report)
                rows = json.loads(report.read_text())["terrains"]
                route_rates.append([rows[key]["success"] / rows[key]["total"] for key in terrain_keys])
            student.train()
            env.evaluation_occlusion = None
            obs, _ = env.reset()
            if intervention is not None:
                intervention.reset(torch.ones_like(intervention.student_only))
            for index, rates in enumerate(zip(*route_rates)):
                terrain_passes[index] = terrain_passes[index] + 1 if min(rates) >= .9 else 0
                if intervention is None and args.teacher_decay_rounds is None and terrain_passes[index] == 2:
                    terrain_beta[index] = round(max(0., terrain_beta[index].item() - .1), 2)
                    terrain_passes[index] = 0
            next_takeover = terrain_beta.tolist()
            if args.teacher_decay_rounds is not None:
                next_remaining = max(0.0, 1.0 - (iteration + 1 - start_iteration) / args.teacher_decay_rounds)
                next_takeover = [fraction * next_remaining for fraction in initial_takeover]
            checks.append(dict(iteration=iteration, success_clean=dict(zip(terrain_keys, route_rates[0])),
                               success_occluded=dict(zip(terrain_keys, route_rates[1])),
                               next_teacher_fraction=dict(zip(terrain_keys, next_takeover)) if intervention is None else None))
            (args.output / "takeover_checks.json").write_text(json.dumps(checks, indent=2))
        if args.adaptive_takeover and not args.terrain_takeover and (iteration % 20 == 0 or iteration == args.iterations):
            with torch.no_grad():
                obs, _ = env.reset()
                alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
                error_sum = torch.zeros((), device=env.device)
                samples = torch.zeros((), device=env.device)
                for _ in range(200):
                    state = obs["student"][:, student.visual_cells:student.visual_cells + 99]
                    error = (state[:, :2] - state[:, -3:-1]).norm(dim=1)
                    error_sum += error[alive].sum()
                    samples += alive.sum()
                    obs, _, done, _ = env.step(student.act_inference(obs))
                    alive &= ~done.reshape(-1).bool()
                survival = float(alive.float().mean())
                tracking_error = float(error_sum / samples.clamp_min(1))
                obs, _ = env.reset()
            passed = survival >= .90 and tracking_error <= .35
            passes = passes + 1 if passed else 0
            previous_beta = beta
            if passes == 2:
                beta = round(max(0.0, beta - .10), 2)
                passes = 0
            check = dict(iteration=iteration, survival=survival, velocity_error_m_s=tracking_error,
                         passed=passed, previous_teacher_fraction=previous_beta, next_teacher_fraction=beta)
            checks.append(check)
            (args.output / "takeover_checks.json").write_text(json.dumps(checks, indent=2))
            print(check, flush=True)
        if iteration == start_iteration or iteration % 20 == 0 or iteration == args.iterations:
            torch.save(dict(model=student.state_dict(), optimizer=optimizer.state_dict(), iteration=iteration),
                       args.output / f"student_{iteration}.pt")
            if args.finetune_reconstructor:
                torch.save(dict(model=reconstructor.state_dict(), config=reconstruction_config,
                                optimizer=reconstruction_optimizer.state_dict(), iteration=iteration),
                           args.output / f"reconstructor_{iteration}.pt")
            (args.output / "history.json").write_text(json.dumps(history, indent=2))
finally:
    env.close()
app.close()
