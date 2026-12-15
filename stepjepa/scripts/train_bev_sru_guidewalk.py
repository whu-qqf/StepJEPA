"""Two-stage GuideWalk distillation and PPO adaptation for frozen BEV-SRU students."""

import argparse
import json
import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher", type=Path, required=True)
parser.add_argument("--reconstructor", type=Path,
                    help="Frozen BEV-SRU checkpoint. Required except in depth8_only mode.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--mode", choices=("elev_support", "elev_only", "depth8_only"), required=True)
parser.add_argument("--num-envs", type=int, default=1024)
parser.add_argument("--stage1-iterations", type=int, default=2000)
parser.add_argument("--stage2-iterations", type=int, default=1500, help="Total number of PPO updates")
checkpoints = parser.add_mutually_exclusive_group()
checkpoints.add_argument("--stage1-checkpoint", type=Path, help="Start PPO from a trained Stage 1 policy")
checkpoints.add_argument("--stage2-resume", type=Path, help="Continue PPO from its first 500 updates")
parser.add_argument("--phase", choices=("distill", "ppo", "resume", "alignment"), help=argparse.SUPPRESS)
parser.add_argument("--stage1-batch-size", type=int, default=512)
parser.add_argument("--stage2-bc-weight", type=float, default=2.0)
parser.add_argument("--stage2-entropy-coef", type=float, default=.001)
parser.add_argument("--stage2-learning-rate", type=float, default=5e-5)
parser.add_argument("--stage2-action-std", type=float, default=.15)
parser.add_argument("--stage2-action-std-max", type=float, default=.20)
parser.add_argument("--smoke", action="store_true", help="Run five Stage 1 and five Stage 2 updates")
parser.add_argument("--alignment-only", action="store_true", help="Run online geometry/reconstruction self-check only")
parser.add_argument("--risk-enter", type=float, default=.8)
parser.add_argument("--risk-release", type=float, default=.35)
parser.add_argument("--risk-hold-steps", type=int, default=8)
parser.add_argument("--risk-release-steps", type=int, default=4)
parser.add_argument("--risk-student-fraction", type=float, default=.2)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.mode != "depth8_only" and (args.reconstructor is None or not args.reconstructor.is_file()):
    parser.error(f"Missing frozen BEV-SRU checkpoint: {args.reconstructor}")
if not args.teacher.is_file():
    parser.error(f"Missing frozen WYS teacher checkpoint: {args.teacher}")
for checkpoint in (args.stage1_checkpoint, args.stage2_resume):
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"Missing student checkpoint: {checkpoint}")
if args.stage1_iterations < 0 or args.stage2_iterations < 0:
    parser.error("Training iteration counts must be nonnegative")
if not (0 <= args.risk_release < args.risk_enter):
    parser.error("Require 0 <= risk-release < risk-enter")
if args.stage1_batch_size <= 0 or args.stage2_action_std <= 0:
    parser.error("Stage 1 batch size and Stage 2 action standard deviation must be positive")
if args.stage2_action_std_max < args.stage2_action_std:
    parser.error("Stage 2 action standard deviation cap must be at least its initial value")

stage1_iterations = 5 if args.smoke else args.stage1_iterations
stage2_iterations = 5 if args.smoke else args.stage2_iterations
ppo_boundary = 2 if args.smoke else 500

if args.phase is None:
    if args.stage2_resume is not None and stage2_iterations <= ppo_boundary:
        parser.error("--stage2-iterations must exceed the PPO resume iteration")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.alignment_only:
        phases = ["alignment"]
    elif args.stage2_resume is not None:
        phases = ["resume"]
    else:
        phases = ["ppo"] if args.stage1_checkpoint else ["distill", "ppo"]
        if stage2_iterations > ppo_boundary:
            phases.append("resume")
    for phase in phases:
        result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()),
                                 *sys.argv[1:], "--phase", phase])
        if result.returncode:
            raise SystemExit(f"{phase} exited with status {result.returncode}")
        if phase != "alignment":
            if phase == "distill":
                checkpoint_name = "stage1_final.pt"
            elif phase == "ppo" and stage2_iterations > ppo_boundary:
                checkpoint_name = f"stage2_{ppo_boundary}.pt"
            else:
                checkpoint_name = "stage2_final.pt"
            if not (args.output / checkpoint_name).is_file():
                raise SystemExit(f"{phase} exited before writing {checkpoint_name}")
    sys.exit(0)

simulation_app = AppLauncher(args).app

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab_tasks.utils import load_cfg_from_registry

from common import make_env_and_policy
from fpm.guidewalk_policy import GuideWalkActorCritic
from fpm.teacher_takeover import TeacherTakeover
from fpm.terrains import TRAINING_TERRAINS_CFG


TASK = "FPM-G1-Play-v0"
ROLLOUT_STEPS = 24
GAMMA = .99
LAMBDA = .95
PPO_CLIP = .2
BC_WEIGHT = args.stage2_bc_weight
ENTROPY_COEF = args.stage2_entropy_coef


def make_observations(student, critic):
    return {"student": student, "critic": critic}


def compute_gae(rewards, dones, values, last_value, gamma=GAMMA, lam=LAMBDA):
    advantage = torch.zeros_like(last_value)
    returns = torch.empty_like(values)
    for step in reversed(range(len(rewards))):
        next_value = last_value if step == len(rewards) - 1 else values[step + 1]
        alive = 1.0 - dones[step].float()
        delta = rewards[step] + gamma * next_value * alive - values[step]
        advantage = delta + gamma * lam * alive * advantage
        returns[step] = advantage + values[step]
    return returns, returns - values


def update_stage1(policy, optimizer, student_obs, critic_obs, teacher_actions, returns, batch_size):
    order = torch.randperm(len(student_obs), device=student_obs.device)
    bc_values, value_values = [], []
    for indices in order.split(batch_size):
        obs = make_observations(student_obs[indices], critic_obs[indices])
        prediction = policy.mean(obs)
        value = policy.value(obs).squeeze(-1)
        bc_loss = (prediction - teacher_actions[indices]).square().mean()
        value_loss = (value - returns[indices]).square().mean()
        loss = bc_loss + value_loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite Stage 1 loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        bc_values.append(bc_loss.detach())
        value_values.append(value_loss.detach())
    return torch.stack(bc_values).mean().item(), torch.stack(value_values).mean().item()


def update_stage2(policy, optimizer, student_obs, critic_obs, actions, old_log_prob,
                  old_values, advantages, returns, teacher_actions, epochs=5, mini_batches=4):
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    batch_count = len(student_obs)
    batch_size = batch_count // mini_batches
    totals = {key: [] for key in ("ppo_loss", "bc_loss", "value_loss")}
    for _ in range(epochs):
        indices = torch.randperm(batch_count, device=student_obs.device)[:batch_size * mini_batches]
        for batch_ids in indices.split(batch_size):
            obs = make_observations(student_obs[batch_ids], critic_obs[batch_ids])
            distribution = policy.distribution(obs)
            log_prob = distribution.log_prob(actions[batch_ids]).sum(-1)
            entropy = distribution.entropy().sum(-1).mean()
            ratio = (log_prob - old_log_prob[batch_ids]).exp()
            surrogate = -advantages[batch_ids] * ratio
            clipped = -advantages[batch_ids] * ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP)
            ppo_loss = torch.maximum(surrogate, clipped).mean()
            value = policy.value(obs).squeeze(-1)
            clipped_value = old_values[batch_ids] + (value - old_values[batch_ids]).clamp(-PPO_CLIP, PPO_CLIP)
            value_loss = torch.maximum(
                (value - returns[batch_ids]).square(),
                (clipped_value - returns[batch_ids]).square(),
            ).mean()
            bc_loss = (distribution.mean - teacher_actions[batch_ids]).square().mean()
            loss = ppo_loss + value_loss - ENTROPY_COEF * entropy + BC_WEIGHT * bc_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite Stage 2 loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                policy.log_std.clamp_(max=math.log(args.stage2_action_std_max))
            totals["ppo_loss"].append(ppo_loss.detach())
            totals["bc_loss"].append(bc_loss.detach())
            totals["value_loss"].append(value_loss.detach())
    return {key: torch.stack(value).mean().item() for key, value in totals.items()}


def main():
    torch.set_num_threads(4)
    seed = 411
    torch.manual_seed(seed)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = seed
    agent.seed = seed
    cfg.scene.num_envs = args.num_envs
    command = cfg.commands.base_velocity
    command.heading_command = False
    command.ranges.lin_vel_x = (0.0, 1.0)
    command.ranges.lin_vel_y = (-0.2, 0.2)
    command.ranges.ang_vel_z = (-1.0, 1.0)
    terrain = deepcopy(TRAINING_TERRAINS_CFG)
    terrain.seed = seed
    cfg.scene.terrain.terrain_generator = terrain
    terrain_names = list(terrain.sub_terrains)
    if len(terrain_names) != 9 or any(name.startswith("ood_") for name in terrain_names):
        raise RuntimeError(f"Unexpected training terrain set: {terrain_names}")
    iterations_stage1 = stage1_iterations if args.phase == "distill" else 0
    start_iteration = ppo_boundary if args.phase == "resume" else 0
    stop_iteration = min(ppo_boundary, stage2_iterations) if args.phase == "ppo" else stage2_iterations
    if args.phase == "resume":
        input_checkpoint = args.stage2_resume or args.output / f"stage2_{ppo_boundary}.pt"
    elif args.phase == "ppo":
        input_checkpoint = args.stage1_checkpoint or args.output / "stage1_final.pt"
    else:
        input_checkpoint = None
    config_path = args.output / "config.json"
    config = {
        "task": TASK,
        "mode": args.mode,
        "teacher": str(args.teacher.resolve()),
        "teacher_frozen": True,
        "reconstructor": str(args.reconstructor.resolve()) if args.mode != "depth8_only" else None,
        "reconstructor_frozen": args.mode != "depth8_only",
        "num_envs": args.num_envs,
        "stage1_iterations": stage1_iterations if args.phase == "distill" else 0,
        "stage1_checkpoint": str(args.stage1_checkpoint.resolve()) if args.stage1_checkpoint else None,
        "stage2_resume": str(args.stage2_resume.resolve()) if args.stage2_resume else None,
        "stage2_iterations": 0 if args.alignment_only else stage2_iterations,
        "stage2_restart_after": ppo_boundary if not args.alignment_only and stage2_iterations > ppo_boundary else None,
        "rollout_steps_per_env": ROLLOUT_STEPS,
        "seed": seed,
        "terrain_names": terrain_names,
        "training_terrain_registry": "fpm.terrains.TRAINING_TERRAINS_CFG",
        "ood_terrain_training": False,
        "corridor_wall_training": False,
        "strip_occlusion_probability": .5,
        "strip_area_fraction": .5,
        "command_fractions": {"standing": command.rel_standing_envs, "turning": command.rel_turning_envs},
        "command_ranges": {"lin_vel_x": [0.0, 1.0], "lin_vel_y": [-0.2, 0.2],
                           "ang_vel_z": [-1.0, 1.0], "heading_command": False},
        "stage1": {"name": "risk_takeover_DAgger_plus_critic_GAE", "risk_enter": args.risk_enter,
                   "risk_release": args.risk_release, "hold_steps": args.risk_hold_steps,
                   "release_steps": args.risk_release_steps, "student_fraction": args.risk_student_fraction,
                   "learning_rate": 3e-4, "minibatch_size": args.stage1_batch_size},
        "stage2": {"name": "GuideWalk_teacher_anchored_PPO", "bc_weight": BC_WEIGHT,
                   "action_std_initial": args.stage2_action_std,
                   "action_std_max": args.stage2_action_std_max,
                   "entropy_coef": ENTROPY_COEF, "learning_rate": args.stage2_learning_rate},
    }
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    env, teacher, _ = make_env_and_policy(
        TASK, cfg, agent, str(args.teacher), args.device,
        bev_checkpoint=str(args.reconstructor) if args.mode != "depth8_only" else None,
        closed_loop_mode=args.mode,
    )
    try:
        obs = env.get_observations()
        if "student" not in obs or "critic" not in obs:
            raise RuntimeError("Expected online student and privileged critic observations")
        policy = GuideWalkActorCritic(args.mode, obs["student"].shape[-1], obs["critic"].shape[-1],
                                     env.num_actions, action_std=args.stage2_action_std).to(env.device)
        if input_checkpoint is not None:
            saved = torch.load(input_checkpoint, map_location="cpu", weights_only=True)
            expected_stage = 2 if args.phase == "resume" else 1
            if (saved["mode"] != args.mode or saved["critic_dim"] != obs["critic"].shape[-1]
                    or saved.get("stage", expected_stage) != expected_stage):
                raise ValueError(f"Incompatible Stage {expected_stage} checkpoint: {input_checkpoint}")
            if args.phase == "resume" and saved["iteration"] != start_iteration:
                raise ValueError(f"Expected a Stage 2 checkpoint at iteration {start_iteration}: {input_checkpoint}")
            policy.load_state_dict(saved["model"], strict=True)
            if args.phase == "ppo":
                with torch.no_grad():
                    policy.log_std.fill_(math.log(args.stage2_action_std))
            print(f"Loaded {input_checkpoint} with action_std={policy.log_std.exp().mean().item():.9f}",
                  flush=True)
        learning_rate = 3e-4 if args.phase == "distill" else args.stage2_learning_rate
        optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        (args.output / "observation_shapes.json").write_text(json.dumps({
            "student_raw_dim": obs["student"].shape[-1],
            "actor_feature_dim": {"elev_support": 299, "elev_only": 201, "depth8_only": 201}[args.mode],
            "critic_dim": obs["critic"].shape[-1],
            "actions": env.num_actions,
        }, indent=2) + "\n")
        takeover = TeacherTakeover(
            env.num_envs, env.device, enter=args.risk_enter, release=args.risk_release,
            hold_steps=args.risk_hold_steps, release_steps=args.risk_release_steps,
            student_fraction=args.risk_student_fraction,
        )
        episode_steps = torch.zeros(env.num_envs, device=env.device)
        episode_returns = torch.zeros_like(episode_steps)
        finished_lengths, finished_returns = [], []
        if args.mode != "depth8_only":
            print("[INFO] Warming the same-frame 8-frame window before any policy training", flush=True)
            for _ in range(60):
                with torch.inference_mode():
                    action = teacher(obs)
                    obs, _, _, _ = env.step(action)
                if env.alignment_diagnostics is not None:
                    break
            diagnostics = getattr(env, "alignment_diagnostics", None)
            if diagnostics is None:
                raise RuntimeError("Online alignment self-check produced no valid 8-frame window")
            diagnostics_path = args.output / "online_alignment_debug.pt"
            if not diagnostics_path.exists():
                torch.save(env.alignment_debug, diagnostics_path)
            print("[ONLINE ALIGNMENT CHECK]", diagnostics, flush=True)
            if not (3.0 <= diagnostics["coarse_mae_cm"] <= 10.0):
                raise RuntimeError(f"BEV coarse-map MAE outside the expected 3–10 cm range: {diagnostics}")
            if not (3.0 <= diagnostics["prediction_mae_cm"] <= 5.0):
                raise RuntimeError(f"Frozen BEV-SRU MAE outside the expected 3–5 cm range: {diagnostics}")
        else:
            if obs["student"].shape[-1] != 99 + 8 * 18 * 32 or not torch.isfinite(obs["student"]).all():
                raise RuntimeError("Depth8 online window failed shape or finite-value checks")
            print("[ONLINE ALIGNMENT CHECK] depth8 shape/finite check passed", flush=True)
        if args.phase == "alignment":
            (args.output / "training.jsonl").touch()
            print("[INFO] Alignment-only run complete. No policy optimizer was stepped.", flush=True)
            return

        def rollout(stage):
            nonlocal obs
            student_rows, critic_rows, targets = [], [], []
            actions, log_probs, values, rewards, dones = [], [], [], [], []
            takeover_steps = 0
            for _ in range(ROLLOUT_STEPS):
                with torch.no_grad():
                    target = teacher(obs)
                    mean = policy.mean(obs)
                    value = policy.value(obs).squeeze(-1)
                    if stage == 1:
                        student_action = mean
                        gravity_z = obs["student"][:, 8]
                        tilt = (-gravity_z).clamp(-1, 1).acos()
                        action_gap = (target - mean).square().mean(-1).sqrt()
                        execute_teacher, _, _ = takeover.select(torch.maximum(action_gap, 2 * tilt))
                        action = torch.where(execute_teacher[:, None], target, student_action)
                        takeover_steps += int(execute_teacher.sum())
                    else:
                        distribution = policy.distribution(obs)
                        action = distribution.sample()
                        log_probs.append(distribution.log_prob(action).sum(-1))
                        values.append(value)
                        actions.append(action)
                    student_rows.append(obs["student"].clone())
                    critic_rows.append(obs["critic"].clone())
                    targets.append(target.clone())
                obs, reward, done, extras = env.step(action)
                reward = reward.reshape(-1)
                done = done.reshape(-1).bool()
                episode_steps.add_(1)
                episode_returns.add_(reward)
                if done.any():
                    finished_lengths.extend(episode_steps[done].tolist())
                    finished_returns.extend(episode_returns[done].tolist())
                    episode_steps[done] = 0
                    episode_returns[done] = 0
                if "time_outs" in extras:
                    timeout = extras["time_outs"].reshape(-1).to(reward.dtype)
                    reward = reward + GAMMA * value * timeout
                rewards.append(reward)
                dones.append(done)
                if stage == 1:
                    takeover.reset(done)
            data = {
                "student": torch.stack(student_rows),
                "critic": torch.stack(critic_rows),
                "teacher": torch.stack(targets),
                "reward": torch.stack(rewards),
                "done": torch.stack(dones),
                "mean_reward": torch.stack(rewards).mean().item(),
                "takeover_fraction": takeover_steps / (ROLLOUT_STEPS * env.num_envs) if stage == 1 else None,
            }
            if stage == 2:
                data["actions"] = torch.stack(actions)
                data["log_prob"] = torch.stack(log_probs)
                data["values"] = torch.stack(values)
            with torch.no_grad():
                data["last_value"] = policy.value(obs).squeeze(-1)
            return data

        log_stream = (args.output / "training.jsonl").open("a")
        for iteration in range(1, iterations_stage1 + 1):
            data = rollout(stage=1)
            flat_student = data["student"].flatten(0, 1)
            flat_critic = data["critic"].flatten(0, 1)
            flat_teacher = data["teacher"].flatten(0, 1)
            returns, _ = compute_gae(data["reward"], data["done"],
                                     torch.stack([policy.value(make_observations(data["student"][step],
                                                                                 data["critic"][step])).squeeze(-1).detach()
                                                  for step in range(ROLLOUT_STEPS)]),
                                     data["last_value"])
            bc_loss, value_loss = update_stage1(policy, optimizer, flat_student, flat_critic,
                                                flat_teacher, returns.flatten(),
                                                batch_size=args.stage1_batch_size)
            row = {"stage": 1, "iteration": iteration, "bc_loss": bc_loss,
                   "value_loss": value_loss, "mean_reward": data["mean_reward"],
                   "takeover_fraction": data["takeover_fraction"],
                   "action_std": policy.log_std.exp().mean().item()}
            log_stream.write(json.dumps(row) + "\n")
            log_stream.flush()
            if iteration == 1 or iteration % 10 == 0 or iteration == iterations_stage1:
                print(row, flush=True)

        if args.phase == "distill":
            log_stream.close()
            save_checkpoint(policy, obs, stage=1, iteration=iterations_stage1, name="stage1_final.pt")
            return

        for iteration in range(start_iteration + 1, stop_iteration + 1):
            data = rollout(stage=2)
            returns, advantages = compute_gae(data["reward"], data["done"], data["values"], data["last_value"])
            flat = lambda key: data[key].flatten(0, 1)
            metrics = update_stage2(policy, optimizer, flat("student"), flat("critic"),
                                    flat("actions"), flat("log_prob"), flat("values"),
                                    advantages.flatten(), returns.flatten(), flat("teacher"))
            mean_len = sum(finished_lengths) / len(finished_lengths) if finished_lengths else 0.0
            row = {"stage": 2, "iteration": iteration, **metrics,
                   "mean_reward": data["mean_reward"], "mean_ep_len": mean_len,
                   "action_std": policy.log_std.exp().mean().item()}
            log_stream.write(json.dumps(row) + "\n")
            log_stream.flush()
            if iteration == start_iteration + 1 or iteration % 10 == 0 or iteration == stop_iteration:
                print(row, flush=True)

        log_stream.close()
        name = "stage2_final.pt" if stop_iteration == stage2_iterations else f"stage2_{stop_iteration}.pt"
        save_checkpoint(policy, obs, stage=2, iteration=stop_iteration, name=name)
    finally:
        env.close()


def save_checkpoint(policy, obs, *, stage, iteration, name):
    path = args.output / name
    temporary = path.with_suffix(".tmp")
    torch.save({"model": policy.state_dict(), "stage": stage, "iteration": iteration,
                "mode": args.mode, "critic_dim": obs["critic"].shape[-1]}, temporary)
    temporary.replace(path)


try:
    main()
finally:
    simulation_app.close()
