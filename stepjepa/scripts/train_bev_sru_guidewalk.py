"""Two-stage GuideWalk distillation and PPO adaptation for frozen BEV-SRU students."""

import argparse
import json
import math
import subprocess
import sys
import traceback
import time
from copy import deepcopy
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher", type=Path, required=True)
parser.add_argument("--reconstructor", type=Path,
                    help="Frozen BEV-SRU checkpoint. Required except in depth8_only mode.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--mode", choices=("elev_support", "elev_only", "depth8_only", "bev_full"), required=True)
parser.add_argument("--num-envs", type=int, default=1024)
parser.add_argument("--stage1-iterations", type=int, default=2000)
parser.add_argument("--stage2-iterations", type=int, default=1500, help="Total number of PPO updates")
parser.add_argument("--stage2-restart-after", type=int, default=500,
                    help="Restart the simulator/PPO process at this Stage 2 update")
parser.add_argument("--actor-state-noise", action="store_true",
                    help="Apply bounded observation noise only to the student's 99D state")
parser.add_argument("--wys-observation-noise", action="store_true",
                    help="Apply the original WYS observation noise and angular/joint-velocity scales")
parser.add_argument("--task", default="FPM-G1-Train-v0",
                    choices=("FPM-G1-Train-v0", "FPM-G1-WYS-DR-v0"))
parser.add_argument("--action-delay-steps", type=int, default=0,
                    help="Randomize execution delay uniformly from zero through this many control steps")
parser.add_argument("--substep-action-delay", action="store_true",
                    help="Enable GPU-vectorized 200 Hz action delay randomization")
parser.add_argument("--deployment-actuator-emulation", action="store_true")
parser.add_argument("--seed", type=int, default=411)
parser.add_argument("--field-plant-pd", action="store_true", help="F1 WYS nominal field gains and shadow telemetry")
parser.add_argument("--field-profile", default="")
parser.add_argument("--field-position", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--field-rate", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--field-envelope", action=argparse.BooleanOptionalAction, default=False)
parser.add_argument("--field-effort", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--action-delay-profile", choices=("orin_v1", "uniform_test"), default="orin_v1")
parser.add_argument("--action-delay-jitter", type=float, default=.10)
parser.add_argument("--action-delay-max-ms", type=float, default=30.0)
parser.add_argument("--joint-speed-penalty", action="store_true",
                    help="Enable the six-joint 200 Hz knee/ankle soft speed penalty")
parser.add_argument("--joint-speed-penalty-weight", type=float, default=-.03)
parser.add_argument("--joint-speed-soft-limit-knee", type=float, default=9.)
parser.add_argument("--joint-speed-soft-limit-ankle", type=float, default=8.5)
parser.add_argument("--joint-speed-penalty-mode", choices=("mean", "mean_max"), default="mean")
parser.add_argument("--save-interval", type=int, default=500, help="Number of Stage 2 updates per checkpoint")
parser.add_argument("--action-acc-l2-weight", type=float, default=0.0,
                    help="Optional second action-difference penalty, disabled by default")
parser.add_argument("--camera-jitter", action="store_true",
                    help="Reserved; currently rejected until camera calibration ranges are specified")
parser.add_argument("--straight-coverage", action="store_true")
parser.add_argument("--lowspeed-straight-rewards", action="store_true",
                    help="Enable gated low-speed tracking and straight-line rewards")
parser.add_argument("--student-symmetry-augmentation", action="store_true",
                    help="Augment student and critic minibatches with the G1 left-right mirror")
checkpoints = parser.add_mutually_exclusive_group()
checkpoints.add_argument("--stage1-checkpoint", type=Path, help="Start PPO from a trained Stage 1 policy")
checkpoints.add_argument("--stage2-resume", type=Path, help="Continue PPO from --stage2-restart-after")
checkpoints.add_argument("--warm-start-stage2", type=Path,
                         help="Warm-start Stage 2 PPO from an existing Stage 2 checkpoint")
parser.add_argument("--phase", choices=("distill", "ppo", "resume", "warm_start", "alignment"), help=argparse.SUPPRESS)
parser.add_argument("--stage1-batch-size", type=int, default=512)
parser.add_argument("--stage2-bc-weight", type=float, default=2.0)
parser.add_argument("--equivariant-actor", action="store_true")
parser.add_argument("--equivariant-fpm", action="store_true")
parser.add_argument("--joint-limit-rewards", action="store_true")
parser.add_argument("--stage2-flat-bc-weight", type=float, default=.5)
parser.add_argument("--stage2-sym-loss-weight", type=float, default=1.)
parser.add_argument("--straight-hold-mode", choices=("window_2s", "full_segment"), default="window_2s")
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
parser.add_argument("--feet-stumble-weight", type=float, default=0.)
parser.add_argument("--terrain-swing-clearance-weight", type=float, default=0.)
parser.add_argument("--speed-wall-weight", type=float, default=0.)
parser.add_argument("--speed-wall-warn", type=float, default=8.5)
parser.add_argument("--speed-wall-red", type=float, default=10.)
parser.add_argument("--speed-wall-red-gain", type=float, default=4.)
parser.add_argument("--stage2-up-stairs-bc-weight", type=float)
parser.add_argument("--up-stairs-terrain", choices=("pyramid_stairs","pyramid_stairs_inv"), default="pyramid_stairs")
parser.add_argument("--extreme-wall", action="store_true")
parser.add_argument("--r2-stairs", action="store_true")
for key in ("riser-impulse", "toe-blocked", "edge-clearance", "toe-landing"):
    parser.add_argument("--"+key+"-weight", type=float, default=0.)
args = parser.parse_args()
split_bc = args.stage2_up_stairs_bc_weight is not None or args.r2_stairs
if (split_bc or args.extreme_wall) and not (args.lowspeed_straight_rewards and args.substep_action_delay):
    parser.error("R2 requires terrain sampling and substep action delay")
extra_rewards = dict(feet_stumble=args.feet_stumble_weight,
                     terrain_swing_clearance=args.terrain_swing_clearance_weight,
                     speed_wall=args.speed_wall_weight)
if args.r2_stairs:
    extra_rewards.update(riser_impulse=args.riser_impulse_weight, toe_blocked=args.toe_blocked_weight,
                         edge_clearance=args.edge_clearance_weight, toe_landing=args.toe_landing_weight)
if args.extreme_wall and not args.speed_wall_weight:
    parser.error("--extreme-wall requires a nonzero speed wall weight")
if any(extra_rewards.values()) and not args.substep_action_delay:
    parser.error("B probe rewards require substep instrumentation")
if args.mode == "bev_full" and args.equivariant_fpm:
    parser.error("bev_full excludes equivariant FPM")
if args.mode != "depth8_only" and (args.reconstructor is None or not args.reconstructor.is_file()):
    parser.error(f"Missing frozen BEV-SRU checkpoint: {args.reconstructor}")
if not args.teacher.is_file():
    parser.error(f"Missing frozen WYS teacher checkpoint: {args.teacher}")
for checkpoint in (args.stage1_checkpoint, args.stage2_resume, args.warm_start_stage2):
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"Missing student checkpoint: {checkpoint}")
if args.stage1_iterations < 0 or args.stage2_iterations < 0:
    parser.error("Training iteration counts must be nonnegative")
if args.stage2_restart_after < 0 or args.action_delay_steps < 0:
    parser.error("Restart boundary and action delay must be nonnegative")
if not (0 <= args.risk_release < args.risk_enter):
    parser.error("Require 0 <= risk-release < risk-enter")
if args.stage1_batch_size <= 0 or args.stage2_action_std <= 0:
    parser.error("Stage 1 batch size and Stage 2 action standard deviation must be positive")
if args.stage2_action_std_max < args.stage2_action_std:
    parser.error("Stage 2 action standard deviation cap must be at least its initial value")
if args.actor_state_noise and args.wys_observation_noise:
    parser.error("--actor-state-noise and --wys-observation-noise are mutually exclusive")
if args.lowspeed_straight_rewards and not args.straight_coverage:
    parser.error("--lowspeed-straight-rewards requires --straight-coverage")
if args.substep_action_delay and args.action_delay_steps:
    parser.error("--substep-action-delay cannot be combined with --action-delay-steps")
if args.action_delay_max_ms % 5 or not 0 <= args.action_delay_max_ms <= 30:
    parser.error("--action-delay-max-ms must be in [0, 30] in multiples of 5 ms")
if not 0 <= args.action_delay_jitter <= 1:
    parser.error("--action-delay-jitter must be in [0, 1]")

if args.save_interval < 1 or not all(math.isfinite(v) and v > 0 for v in
                                     (args.joint_speed_soft_limit_knee, args.joint_speed_soft_limit_ankle)):
    parser.error("Save interval and both soft limits must be positive and finite")
if args.deployment_actuator_emulation and (args.mode not in ("elev_support", "bev_full") or not args.field_profile):
    parser.error("Deployment emulation requires elev_support or bev_full and --field-profile")
if args.field_plant_pd and not (args.deployment_actuator_emulation and args.straight_coverage and
                                (args.equivariant_fpm or args.mode == "bev_full") and args.task == "FPM-G1-WYS-DR-v0"):
    parser.error("F1 requires the WYS DR task with field emulation, coverage and equivariant FPM or bev_full")
field_options = dict(deployment_actuator_emulation=args.deployment_actuator_emulation,
                     field_position=args.field_position, field_rate=args.field_rate,
                     field_envelope=args.field_envelope, field_effort=args.field_effort)
stage1_iterations = 5 if args.smoke else args.stage1_iterations
stage2_iterations = 5 if args.smoke else args.stage2_iterations
ppo_boundary = min(2, stage2_iterations - 1) if args.smoke else args.stage2_restart_after
if args.camera_jitter:
    parser.error("Camera jitter is unsupported until calibrated ranges are specified")

if args.phase is None:
    if args.stage2_resume is not None and stage2_iterations <= ppo_boundary:
        parser.error("--stage2-iterations must exceed the PPO resume iteration")
    if args.stage2_resume is None and args.warm_start_stage2 is None and stage2_iterations > 0:
        if ppo_boundary <= 0:
            parser.error("--stage2-restart-after must be positive when Stage 2 is split")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.alignment_only:
        phases = ["alignment"]
    elif args.stage2_resume is not None:
        phases = ["resume"]
    elif args.warm_start_stage2 is not None:
        phases = ["warm_start"]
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
from fpm.student_symmetry import (
    mirror_actions,
    mirror_critic_observation,
    mirror_student_observation,
    symmetric_flat_probe,
)
from fpm.teacher_takeover import TeacherTakeover
from fpm.terrains import TRAINING_TERRAINS_CFG


TASK = args.task
ACTOR_ENCODING = "wys_rel_v1" if args.wys_observation_noise else "raw"
ROLLOUT_STEPS = 24
GAMMA = .99
LAMBDA = .95
PPO_CLIP = .2
BC_WEIGHT = args.stage2_bc_weight
ENTROPY_COEF = args.stage2_entropy_coef
STAGE2_LOG_RATIO_CLIP = 2.0
STAGE2_APPROX_KL_LIMIT = .03
STAGE2_ACTION_STD_MIN = .10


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


def update_stage1(policy, optimizer, student_obs, critic_obs, teacher_actions, returns, batch_size,
                  mode, symmetry=False):
    if symmetry:
        mirrored_student = mirror_student_observation(student_obs, mode)
        mirrored_critic = mirror_critic_observation(critic_obs)
        mirrored_teacher = mirror_actions(teacher_actions)
        student_obs = torch.cat((student_obs, mirrored_student), dim=0)
        critic_obs = torch.cat((critic_obs, mirrored_critic), dim=0)
        teacher_actions = torch.cat((teacher_actions, mirrored_teacher), dim=0)
        returns = torch.cat((returns, returns), dim=0)
        # Keep the same number of optimizer steps per Stage 1 iteration while
        # doubling examples in each minibatch.
        batch_size *= 2
    order = torch.randperm(len(student_obs), device=student_obs.device)
    bc_values, value_values, gradient_norms = [], [], []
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
        gradient_norms.append(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True).detach())
        optimizer.step()
        bc_values.append(bc_loss.detach())
        value_values.append(value_loss.detach())
    return (torch.stack(bc_values).mean().item(), torch.stack(value_values).mean().item(),
            torch.stack(gradient_norms).mean().item())


def update_stage2(policy, optimizer, student_obs, critic_obs, actions, old_log_prob,
                  old_values, advantages, returns, teacher_actions, mode, symmetry=False,
                  epochs=5, mini_batches=4, flat_env=None, up_env=None):
    grouped = []
    mirrored_student = mirrored_critic = mirrored_teacher = None
    mirrored_old_values = None
    if symmetry:
        mirrored_teacher = mirror_actions(teacher_actions)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    batch_count = len(student_obs)
    batch_size = batch_count // mini_batches
    if symmetry:
        # Cache mirror-side value baselines from the pre-update critic for
        # PPO's clipped value objective without retaining a full mirror batch.
        mirrored_old_values = torch.empty_like(old_values)
        with torch.no_grad():
            for start in range(0, batch_count, batch_size):
                batch_ids = torch.arange(start, min(start + batch_size, batch_count),
                                          device=student_obs.device)
                mirrored_obs = make_observations(
                    mirror_student_observation(student_obs[batch_ids], mode),
                    mirror_critic_observation(critic_obs[batch_ids]),
                )
                mirrored_old_values[batch_ids] = policy.value(mirrored_obs).squeeze(-1)
    totals = {key: [] for key in (
        "ppo_loss", "bc_loss", "bc_loss_orig", "bc_loss_mirror", "value_loss", "sym_loss", "approx_kl", "gradient_norm"
    )}
    stop_updates = False
    actual_ppo_epochs = 0
    for _ in range(epochs):
        actual_ppo_epochs += 1
        indices = torch.randperm(batch_count, device=student_obs.device)[:batch_size * mini_batches]
        for batch_ids in indices.split(batch_size):
            obs = make_observations(student_obs[batch_ids], critic_obs[batch_ids])
            distribution = policy.distribution(obs)
            log_prob = distribution.log_prob(actions[batch_ids]).sum(-1)
            entropy = distribution.entropy().sum(-1).mean()
            log_diff = log_prob - old_log_prob[batch_ids]
            log_ratio = log_diff.clamp(-STAGE2_LOG_RATIO_CLIP, STAGE2_LOG_RATIO_CLIP)
            ratio = log_ratio.exp()
            surrogate = -advantages[batch_ids] * ratio
            clipped = -advantages[batch_ids] * ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP)
            ppo_loss = torch.maximum(surrogate, clipped).mean()
            value = policy.value(obs).squeeze(-1)
            clipped_value = old_values[batch_ids] + (value - old_values[batch_ids]).clamp(-PPO_CLIP, PPO_CLIP)
            value_loss = torch.maximum(
                (value - returns[batch_ids]).square(),
                (clipped_value - returns[batch_ids]).square(),
            ).mean()
            if symmetry:
                mirrored_student = mirror_student_observation(student_obs[batch_ids], mode)
                mirrored_critic = mirror_critic_observation(critic_obs[batch_ids])
                mirrored_obs = make_observations(mirrored_student, mirrored_critic)
                mirrored_mean = policy.mean(mirrored_obs)
                mirrored_value = policy.value(mirrored_obs).squeeze(-1)
                bc_loss_orig = (distribution.mean - teacher_actions[batch_ids]).square().mean()
                bc_loss_mirror = (mirrored_mean - mirrored_teacher[batch_ids]).square().mean()
                bc_loss = 0.5 * (bc_loss_orig + bc_loss_mirror)
                sym_error = (mirrored_mean - mirror_actions(distribution.mean)).square()
                sym_loss = sym_error.mean()
                if flat_env is not None:
                    mse = sym_error.detach().mean(-1)
                    mask = flat_env[batch_ids]
                    grouped.append(torch.stack(((mse * mask).sum(), mask.sum(),
                                                (mse * ~mask).sum(), (~mask).sum())))
                mirrored_clipped_value = mirrored_old_values[batch_ids] + (
                    mirrored_value - mirrored_old_values[batch_ids]
                ).clamp(-PPO_CLIP, PPO_CLIP)
                mirrored_value_loss = torch.maximum(
                    (mirrored_value - returns[batch_ids]).square(),
                    (mirrored_clipped_value - returns[batch_ids]).square(),
                ).mean()
                value_loss = 0.5 * (value_loss + mirrored_value_loss)
            else:
                bc_loss = (distribution.mean - teacher_actions[batch_ids]).square().mean()
                bc_loss_orig = bc_loss
                bc_loss_mirror = bc_loss.new_zeros(())
                sym_loss = ppo_loss.new_zeros(())
            if up_env is not None:
                from fpm.r2_stair import parts as split_parts
                parts = split_parts(flat_env[batch_ids], up_env[batch_ids], args.stage2_flat_bc_weight,
                                    BC_WEIGHT, args.stage2_up_stairs_bc_weight,
                                    distribution.mean - teacher_actions[batch_ids],
                                    mirrored_mean - mirrored_teacher[batch_ids] if symmetry else None)
                bc_term = sum(parts["bc_term_"+k] for k in ("flat", "up_stairs", "other_complex"))
                for key, part in parts.items():
                    totals.setdefault(key, []).append(part.detach())
            elif flat_env is None:
                bc_term = BC_WEIGHT * bc_loss
            else:
                from fpm.b_clearance import bc_parts
                parts = bc_parts(flat_env[batch_ids], args.stage2_flat_bc_weight, BC_WEIGHT,
                                 distribution.mean - teacher_actions[batch_ids],
                                 mirrored_mean - mirrored_teacher[batch_ids] if symmetry else None)
                bc_term = parts["bc_term_flat"] + parts["bc_term_complex"]
                for key, part in parts.items():
                    totals.setdefault(key, []).append(part.detach())
            loss = (ppo_loss + value_loss - ENTROPY_COEF * entropy + bc_term
                    + args.stage2_sym_loss_weight * sym_loss)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite Stage 2 loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            totals["gradient_norm"].append(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True).detach())
            optimizer.step()
            with torch.no_grad():
                policy.log_std.clamp_(min=math.log(STAGE2_ACTION_STD_MIN),
                                      max=math.log(args.stage2_action_std_max))
            totals["ppo_loss"].append(ppo_loss.detach())
            totals["bc_loss"].append(bc_loss.detach())
            totals["bc_loss_orig"].append(bc_loss_orig.detach())
            totals["bc_loss_mirror"].append(bc_loss_mirror.detach())
            totals["value_loss"].append(value_loss.detach())
            totals["sym_loss"].append(sym_loss.detach())
            with torch.no_grad():
                updated_log_prob = policy.distribution(obs).log_prob(actions[batch_ids]).sum(-1)
                minibatch_kl = (old_log_prob[batch_ids] - updated_log_prob).mean()
            totals["approx_kl"].append(minibatch_kl)
            if minibatch_kl.item() > STAGE2_APPROX_KL_LIMIT:
                stop_updates = True
                break
        if stop_updates:
            break
        with torch.no_grad():
            final_log_probs = []
            for start in range(0, batch_count, batch_size):
                batch_ids = torch.arange(start, min(start + batch_size, batch_count),
                                          device=student_obs.device)
                obs = make_observations(student_obs[batch_ids], critic_obs[batch_ids])
                final_log_probs.append(
                    policy.distribution(obs).log_prob(actions[batch_ids]).sum(-1)
                )
            approx_kl = (old_log_prob - torch.cat(final_log_probs)).mean()
        totals["approx_kl"].append(approx_kl)
        if approx_kl.item() > STAGE2_APPROX_KL_LIMIT:
            break
    if grouped:
        fs, fn, cs, cn = torch.stack(grouped).sum(0)
        totals.update(sym_loss_flat=[fs / fn.clamp_min(1)], sym_loss_complex=[cs / cn.clamp_min(1)])
    return {
        **{key: torch.stack(value).mean().item() for key, value in totals.items()},
        "actual_ppo_epochs": actual_ppo_epochs,
    }


def main():
    torch.set_num_threads(4)
    seed = args.seed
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
    cfg.observations.policy.enable_corruption = False
    if args.straight_coverage:
        from fpm.straight import BINS, columns, training_copy
        from fpm.straight_diagnostics import StraightDiagnostics
        from fpm.terrains.generator import StraightTerrainGenerator
        from fpm.mdp.commands import StraightCoverageCommand

        original = columns(TRAINING_TERRAINS_CFG)
        print("[ORIGINAL]", original, [original.count(k) for k in TRAINING_TERRAINS_CFG.sub_terrains], flush=True)
        terrain = training_copy(TRAINING_TERRAINS_CFG, True)
        terrain.class_type = StraightTerrainGenerator
        command.class_type = StraightCoverageCommand
        if args.lowspeed_straight_rewards:
            from isaaclab.managers import RewardTermCfg
            import importlib
            rewards = importlib.import_module("fpm.mdp.rewards")
            full = args.straight_hold_mode == "full_segment"
            if full:
                from fpm.mdp.events import push_by_setting_velocity_and_refresh_straight_ref
                cfg.events.push_robot.func = push_by_setting_velocity_and_refresh_straight_ref
            terms = (
                (rewards.track_lin_vel_xy_fine_exp, 1., .15),
                (rewards.straight_heading_drift_2s_exp, 1. if full else .75, .05 if full else .06),
                (rewards.straight_lateral_drift_2s_exp, .75 if full else .50, .08),
                (rewards.straight_ang_vel_z_exp, .50 if full else .25, .12 if full else .15),
            )
            for func, weight, std in terms:
                setattr(cfg.rewards, func.__name__, RewardTermCfg(
                    func=func, weight=weight, params={"command_name": "base_velocity", "std": std}))
            cfg.rewards.stand_still.params["threshold"] = .08
            print(f"[F] flat_bc_weight={args.stage2_flat_bc_weight} complex_bc_weight={BC_WEIGHT} "
                  f"hold={args.straight_hold_mode} sym_weight={args.stage2_sym_loss_weight}", flush=True)
            command.low_speed_rewards = True
            command.straight_hold_mode = args.straight_hold_mode
    else:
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
    elif args.phase == "warm_start":
        input_checkpoint = args.warm_start_stage2
    elif args.phase == "ppo":
        input_checkpoint = args.stage1_checkpoint or args.output / "stage1_final.pt"
    else:
        input_checkpoint = None
    config_path = args.output / "config.json"
    config = {
        "task": TASK,
        "field_plant_pd": args.field_plant_pd, **field_options,
        "field_profile": args.field_profile,
        "actor_encoding": ACTOR_ENCODING,
        "equivariant_actor": bool(args.equivariant_actor),
        "equivariant_fpm": bool(args.equivariant_fpm),
        "joint_limit_rewards": bool(args.joint_limit_rewards),
        "substep_action_delay": bool(args.substep_action_delay),
        "action_delay_profile": args.action_delay_profile,
        "action_delay_jitter": args.action_delay_jitter,
        "action_delay_max_ms": args.action_delay_max_ms,
        "joint_speed_penalty": bool(args.joint_speed_penalty),
        "joint_speed_penalty_weight": args.joint_speed_penalty_weight,
        "action_acc_l2_weight": args.action_acc_l2_weight,
        "save_interval": args.save_interval,
        "mode": args.mode,
        "teacher": str(args.teacher.resolve()),
        "teacher_frozen": True,
        "reconstructor": str(args.reconstructor.resolve()) if args.mode != "depth8_only" else None,
        "reconstructor_frozen": args.mode != "depth8_only",
        "num_envs": args.num_envs,
        "stage1_iterations": stage1_iterations if args.phase == "distill" else 0,
        "stage1_checkpoint": str(args.stage1_checkpoint.resolve()) if args.stage1_checkpoint else None,
        "stage2_resume": str(args.stage2_resume.resolve()) if args.stage2_resume else None,
        "warm_start_stage2": str(args.warm_start_stage2.resolve()) if args.warm_start_stage2 else None,
        "stage2_iterations": 0 if args.alignment_only else stage2_iterations,
        "stage2_restart_after": ppo_boundary if not args.alignment_only and stage2_iterations > ppo_boundary else None,
        "teacher_corruption": bool(cfg.observations.policy.enable_corruption),
        "foothold_scan_randomization": {
            "noise": False, "xy_drift_m": [0.0, 0.0], "z_drift_m": [0.0, 0.0],
        },
        "student_domain_randomization": {
            "actor_state_noise": args.actor_state_noise,
            "wys_observation_noise": args.wys_observation_noise,
            "wys_actor_encoding": args.wys_observation_noise,
            "ranges": {
                "lin_vel": [-0.10, 0.10], "ang_vel": [-0.05, 0.05],
                "projected_gravity": [-0.03, 0.03], "joint_pos": [-0.01, 0.01],
                "joint_vel": [-0.20, 0.20],
            } if args.actor_state_noise else (
                {"lin_vel": [-0.15, 0.15], "lin_vel_spike_probability": 1e-4,
                 "lin_vel_spike_amplitude": 5.0, "ang_vel": [-0.20, 0.20],
                 "ang_vel_spike_probability": 1e-4, "ang_vel_spike_amplitude": 10.0,
                 "projected_gravity": [-0.05, 0.05], "joint_pos": [-0.01, 0.01],
                 "joint_vel": [-1.50, 1.50], "post_scale": {"ang_vel": 0.2, "joint_vel": 0.05}}
                if args.wys_observation_noise else None),
            "action_delay_steps": args.action_delay_steps,
            "camera_jitter": args.camera_jitter,
            "closed_loop_state_clean": True,
        },
        "physical_domain_randomization": {
            "material_friction": cfg.events.physics_material is not None,
            "mass_scale": [0.8, 1.2], "com_offset_m": [-0.05, 0.05],
            "joint_default_offset_rad": [-0.01, 0.01], "joint_friction": [-0.05, 0.05],
            "pelvis_constant_force_n": [-7.0, 7.0],
            "static_friction": cfg.events.physics_material.params["static_friction_range"],
            "dynamic_friction": cfg.events.physics_material.params["dynamic_friction_range"],
            "restitution": cfg.events.physics_material.params["restitution_range"],
            "actuator_pd_gain_scale": cfg.events.actuator_pd_gains.params["stiffness_distribution_params"],
            "damping_scale": cfg.events.actuator_pd_gains.params["damping_distribution_params"],
            "push_interval_s": cfg.events.push_robot.interval_range_s,
            "push_velocity": cfg.events.push_robot.params["velocity_range"],
            "action_rate_l2": cfg.rewards.action_rate_l2.weight,
            "gravity_assist": cfg.events.gravity_assist is not None,
            "gravity_offset_curriculum": cfg.curriculum.gravity_offset_level is not None,
        },
        "rollout_steps_per_env": ROLLOUT_STEPS,
        "seed": seed,
        "terrain_names": terrain_names,
        "training_terrain_registry": "fpm.terrains.TRAINING_TERRAINS_CFG",
        "ood_terrain_training": False,
        "corridor_wall_training": False,
        "strip_occlusion_probability": .5,
        "strip_area_fraction": .5,
        "command_fractions": {"standing": command.rel_standing_envs, "turning": command.rel_turning_envs},
        "command_resampling_time_s": list(command.resampling_time_range),
        "student_symmetry_augmentation": args.student_symmetry_augmentation,
        "lowspeed_straight_rewards": args.lowspeed_straight_rewards,
        "command_ranges": {"lin_vel_x": [0.0, 1.0], "lin_vel_y": [-0.2, 0.2],
                           "ang_vel_z": [-1.0, 1.0], "heading_command": False},
        "stage1": {"name": "risk_takeover_DAgger_plus_critic_GAE", "risk_enter": args.risk_enter,
                   "risk_release": args.risk_release, "hold_steps": args.risk_hold_steps,
                   "release_steps": args.risk_release_steps, "student_fraction": args.risk_student_fraction,
                   "learning_rate": 3e-4, "minibatch_size": args.stage1_batch_size},
        "stage2": {"name": "GuideWalk_teacher_anchored_PPO", "bc_weight": BC_WEIGHT,
                   "action_std_initial": args.stage2_action_std,
                   "action_std_min": STAGE2_ACTION_STD_MIN,
                   "action_std_max": args.stage2_action_std_max,
                   "entropy_coef": ENTROPY_COEF, "learning_rate": args.stage2_learning_rate,
                   "log_ratio_clip": STAGE2_LOG_RATIO_CLIP,
                   "approx_kl_early_stop": STAGE2_APPROX_KL_LIMIT,
                   "symmetry_loss_weight": args.stage2_sym_loss_weight},
    }
    if args.straight_coverage:
        config.update(straight_coverage=True, terrain_columns=columns(terrain), terrain_rows=terrain.num_rows,
                      command_fractions={name: p for name, p, _, _ in BINS},
                      vx_ranges={name: [lo, hi] for name, _, lo, hi in BINS})
    if args.lowspeed_straight_rewards:
        config["stage2"].update(flat_bc_weight=args.stage2_flat_bc_weight, complex_bc_weight=BC_WEIGHT,
                                straight_hold_mode=args.straight_hold_mode,
                                reward_terms={**{f.__name__: w for f,w,_ in terms}, "stand_still_threshold": .08},
                                reward_std={f.__name__: std for f,_,std in terms},
                                push_cooldown_steps=50 if full else 0, min_reference_age=10,
                                complex_resampling_time_s=list(command.resampling_time_range),
                                flat_resampling_time_s=[5., 10.] if full else [3., 7.],
                                transition_probability=0.5, low_accel_max=0.65, acceleration_bin_ratio=[3, 1])
        if full:
            config["stage2"].update(push_interval_s=cfg.events.push_robot.interval_range_s,
                                    push_velocity_range=cfg.events.push_robot.params["velocity_range"],
                                    probe_interval=50, stand_still_weight=cfg.rewards.stand_still.weight,
                                    stand_still_std=cfg.rewards.stand_still.params["std"])
    if args.joint_limit_rewards:
        from isaaclab.managers import RewardTermCfg
        from fpm.mdp import rewards as reward_fns
        cfg.rewards.dof_pos_limits = RewardTermCfg(func=reward_fns.dof_pos_limits, weight=-2.0)
        cfg.rewards.action_target_pos_limits = RewardTermCfg(func=reward_fns.action_target_pos_limits, weight=-5.0)
        config["joint_limit_rewards"] = {"enabled": True, "dof_pos_limits": -2.0, "action_target_pos_limits": -5.0}
    if args.joint_speed_penalty:
        from isaaclab.managers import RewardTermCfg
        from fpm.mdp import rewards as reward_fns
        knee, ankle = args.joint_speed_soft_limit_knee, args.joint_speed_soft_limit_ankle
        cfg.rewards.joint_speed_limit_penalty = RewardTermCfg(
            func=reward_fns.joint_speed_limit_penalty,
            weight=args.joint_speed_penalty_weight,
            params={"soft_limits": (knee, knee, ankle, ankle, ankle, ankle), "mode": args.joint_speed_penalty_mode},
        )
        config["joint_speed_penalty"] = {
            "enabled": True, "weight": args.joint_speed_penalty_weight,
            "soft_limits_rad_s": {"knee": knee, "ankle_pitch": ankle, "ankle_roll": ankle},
            "aggregation": args.joint_speed_penalty_mode,
        }
    if args.action_acc_l2_weight:
        from isaaclab.managers import RewardTermCfg
        from fpm.mdp import rewards as reward_fns
        cfg.rewards.action_acc_l2 = RewardTermCfg(func=reward_fns.action_acc_l2,
                                                  weight=args.action_acc_l2_weight)
        config["action_acc_l2_weight"] = args.action_acc_l2_weight
    if any(extra_rewards.values()):
        from isaaclab.managers import RewardTermCfg
        from fpm import b_clearance
        params = dict(warn=args.speed_wall_warn, red=args.speed_wall_red, red_gain=args.speed_wall_red_gain)
        config["b_probe"] = dict(weights=extra_rewards, wall=params, other_axis_scale=.5)
        from fpm import r2_stair
        if args.extreme_wall:
            config["b_probe"]["wall"] = dict(warn_knee=14., warn_other=16., red_offset=1.5,
                                               red_gain=args.speed_wall_red_gain)
            params = dict(red_gain=args.speed_wall_red_gain)
        if args.r2_stairs:
            config["geometry"] = dict(cap=r2_stair.CAP, radius=.01, spacing=.01, margin=.06,
                                      impulse_threshold_N=20., terrain=args.up_stairs_terrain)
        for name, weight in extra_rewards.items():
            module = r2_stair if (args.extreme_wall and name=="speed_wall") or not hasattr(b_clearance,name) else b_clearance
            if weight:
                setattr(cfg.rewards, name, RewardTermCfg(func=getattr(module, name), weight=weight,
                                                       params=params if name == "speed_wall" else {}))
    if split_bc:
        config["stage2"]["up_stairs_terrain"] = args.up_stairs_terrain
        config["stage2"]["up_stairs_bc_weight"] = BC_WEIGHT if args.stage2_up_stairs_bc_weight is None else args.stage2_up_stairs_bc_weight
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    if args.field_plant_pd:
        from fpm.f1_diagnostics import nominal_gains, check_plant, Shadow
        nominal_gains(cfg.scene.robot.actuators, args.field_profile)
    env, teacher, _ = make_env_and_policy(
        TASK, cfg, agent, str(args.teacher), args.device,
        bev_checkpoint=str(args.reconstructor) if args.mode != "depth8_only" else None,
        closed_loop_mode=args.mode,
        actor_state_noise=args.actor_state_noise,
        wys_observation_noise=args.wys_observation_noise,
        action_delay_steps=args.action_delay_steps,
        substep_action_delay=args.substep_action_delay,
        action_delay_profile=args.action_delay_profile,
        action_delay_jitter=args.action_delay_jitter,
        action_delay_max_ms=args.action_delay_max_ms,
        joint_speed_penalty=args.joint_speed_penalty,
        action_acc_l2_weight=args.action_acc_l2_weight,
        field_profile=args.field_profile, **field_options,
        camera_jitter=args.camera_jitter,
        equivariant_fpm=args.equivariant_fpm,
    )
    try:
        if args.field_plant_pd:
            check_plant(env)
        up_mask = None
        audit = None
        if split_bc or args.extreme_wall:
            from fpm import r2_stair
            u = env.unwrapped
            cmd = u.command_manager.get_term("base_velocity")
            flat_mask, up_mask = r2_stair.buckets(u.scene.terrain.terrain_types, cmd.layout["columns"], args.up_stairs_terrain)
            assert torch.equal(flat_mask,cmd.sampler.flat)
            if u.num_envs == 1024:
                assert (int(flat_mask.sum()), int(up_mask.sum())) == (93,140)
        if any(extra_rewards.values()):
            b_clearance.install(env.unwrapped, r2_stair.Geometry(u, up_mask) if args.r2_stairs else None)
        diag = None

        def check_substep_targets():
            term = env.unwrapped.action_manager.get_term("joint_pos")
            jitter = term.cfg.action_delay_jitter
            max_ms = term.cfg.action_delay_max_ms
            term.cfg.action_delay_jitter = 0.0
            try:
                if term.field_drive is not None:
                    from fpm.field_probe import verify_targets
                    verify_targets(env)
                    return
                patterns = {
                    2: [-1, -1, 0, 0],
                    4: [-1, -1, -1, -1, 0, 0, 0, 0],
                    5: [-1, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1],
                    6: [-1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1],
                }
                for delay, pattern in patterns.items():
                    env.reset()
                    if delay > term._max_substeps:
                        continue
                    term._episode_delay.fill_(delay)
                    term._target_trace.clear()
                    initial_target = term.queue.applied_target.clone()
                    term._trace_targets = True
                    targets = []
                    num_actions = len(pattern) // 4
                    for action_index in range(num_actions):
                        action = torch.full((env.num_envs, env.num_actions), .05 * (action_index + 1),
                                            device=env.device)
                        if diag:
                            diag.prepare(action)
                        env.step(action)
                        slot = (term.queue.write_slot - 1) % term.queue.capacity
                        targets.append(term.queue.targets[:, slot].clone())
                    trace = torch.stack(term._target_trace)
                    expected = torch.stack([initial_target if index < 0 else targets[index]
                                            for index in pattern])
                    torch.testing.assert_close(trace, expected, rtol=0., atol=1e-7)
                    print(f"[PHYSX SUBSTEP TARGET] {delay * 5} ms latency and reset-held default passed",
                          flush=True)
            finally:
                term._trace_targets = False
                term._target_trace.clear()
                term.cfg.action_delay_jitter = jitter
                term.cfg.action_delay_max_ms = max_ms
                env.reset()
                term._main_hist.zero_()
                term._delay_hist.zero_()
                term.queue.applied_delay_histogram.zero_()
                term.queue.reset_queue_errors.zero_()
                if getattr(env, "substep_diagnostics", None) is not None:
                    env.substep_diagnostics.samples.clear()
                    env.substep_diagnostics.completed_episodes.zero_()
                    env.substep_diagnostics.episode_over10.zero_()
        # Keep the extra trace resets out of the warm-start alignment sample.
        trace = args.smoke and args.substep_action_delay
        if trace and args.phase != "warm_start":
            check_substep_targets()
        if args.straight_coverage:
            diag = StraightDiagnostics(env.unwrapped, args.output / "straight_diagnostics.jsonl")
            diag.attach(env.unwrapped.termination_manager)
            (args.output / f"layout_{args.phase}.json").write_text(json.dumps(diag.term.layout, indent=2))

        obs = env.get_observations()
        if args.mode == "bev_full":
            assert obs["student"].shape == (args.num_envs, 1065)
            assert not any(hasattr(env, name) for name in ("_prev_fpm_state", "_eq_fpm", "closed_loop_scan"))
            print("[BEV FULL] 1065D student, no FPM or local scan", flush=True)
        if args.smoke and args.wys_observation_noise:
            # Compare clean encoding to the corresponding WYS terms in StepJEPA order.
            raw = env.states[-1]
            robot = env.unwrapped.scene["robot"].data
            env.wys_observation_noise = False
            try:
                clean = env._actor_state_for_student(raw, robot.default_joint_pos, robot.default_joint_vel)
            finally:
                env.wys_observation_noise = True
            ref = obs["policy"]
            torch.testing.assert_close(clean, torch.cat((ref[:, :9], ref[:, 12:99], ref[:, 9:12]), dim=-1))
            if torch.equal(clean, obs["student"][:, :99]):
                raise RuntimeError("Missing student noise")
            print("[WYS] clean 99D parity passed, noisy student differs", flush=True)
        if "student" not in obs or "critic" not in obs:
            raise RuntimeError("Expected online student and privileged critic observations")
        policy = GuideWalkActorCritic(args.mode, obs["student"].shape[-1], obs["critic"].shape[-1],
                                     env.num_actions, action_std=args.stage2_action_std,
                                     equivariant_actor=args.equivariant_actor).to(env.device)
        if input_checkpoint is not None:
            saved = torch.load(input_checkpoint, map_location="cpu", weights_only=True)
            if args.phase == "resume":
                defaults = dict(substep_action_delay=False, action_delay_profile="orin_v1",
                                action_delay_jitter=.10, action_delay_max_ms=30.,
                                joint_speed_penalty=False, joint_speed_penalty_weight=-.03,
                                joint_speed_soft_limit_knee=9., joint_speed_soft_limit_ankle=8.5,
                                joint_speed_penalty_mode="mean",
                                action_acc_l2_weight=0.)
                defaults.update(deployment_actuator_emulation=False, field_position=True, field_rate=True,
                                field_envelope=False, field_effort=True, field_plant_pd=False)
                for key, default in defaults.items():
                    if saved.get(key, default) != getattr(args, key):
                        raise ValueError(f"Resume configuration mismatch for {key}")
            expected_stage = 2 if args.phase in ("resume", "warm_start") else 1
            saved_stage = saved.get("stage")
            stage_ok = saved_stage == expected_stage or (args.phase == "warm_start" and saved_stage is None)
            if (saved.get("equivariant_actor", False) != args.equivariant_actor or saved.get("equivariant_fpm", False) != args.equivariant_fpm or saved.get("joint_limit_rewards", False) != args.joint_limit_rewards
                    or saved["mode"] != args.mode or saved["critic_dim"] != obs["critic"].shape[-1]
                    or saved.get("actor_encoding", "raw") != ACTOR_ENCODING or not stage_ok):
                raise ValueError(f"Incompatible Stage {expected_stage} checkpoint: {input_checkpoint}")
            if args.phase == "resume" and saved["iteration"] != start_iteration:
                raise ValueError(f"Expected a Stage 2 checkpoint at iteration {start_iteration}: {input_checkpoint}")
            policy.load_state_dict(saved["model"], strict=True)
            print("source_action_std", policy.log_std.exp().mean().item(), flush=True)
            if args.phase in ("ppo", "warm_start"):
                with torch.no_grad():
                    policy.log_std.fill_(math.log(args.stage2_action_std))
            print(f"Loaded {input_checkpoint} with action_std={policy.log_std.exp().mean().item():.9f}",
                  flush=True)
        learning_rate = 3e-4 if args.phase == "distill" else args.stage2_learning_rate
        optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        (args.output / "observation_shapes.json").write_text(json.dumps({
            "student_raw_dim": obs["student"].shape[-1],
            "actor_feature_dim": {"bev_full": 227, "elev_support": 299, "elev_only": 201, "depth8_only": 201}[args.mode],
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
                    if diag:
                        diag.prepare(action, torch.ones_like(diag.age, dtype=torch.bool))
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
            if not all(math.isfinite(float(value)) for value in diagnostics.values()):
                raise RuntimeError(f"Non-finite online alignment diagnostics: {diagnostics}")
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

        if diag:
            diag.flush(0, 0)
        if getattr(env, "substep_diagnostics", None) is not None:
            env.substep_diagnostics.flush(0, 0, args.output)

        if args.extreme_wall:
            from fpm.r2_stats import Audit
            audit = Audit(u, up_mask, args.output)

        def rollout(stage):
            nonlocal obs
            student_rows, critic_rows, targets, flat_rows = [], [], [], []
            actions, log_probs, values, rewards, dones = [], [], [], [], []
            takeover_steps = 0
            for _ in range(ROLLOUT_STEPS):
                with torch.no_grad():
                    target = teacher(obs)
                    mean = policy.mean(obs)
                    value = policy.value(obs).squeeze(-1)
                    if stage == 1:
                        student_action = mean
                        gravity_z = obs["policy" if args.wys_observation_noise else "student"][:, 8]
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
                if args.lowspeed_straight_rewards:
                    flat_rows.append(env.unwrapped.command_manager.get_term("base_velocity").sampler.flat.clone())
                if diag:
                    diag.prepare(action, execute_teacher if stage == 1 else None)
                obs, reward, done, extras = env.step(action)
                if audit is not None:
                    audit.record(done)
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
            if args.lowspeed_straight_rewards:
                data["flat_env"] = torch.stack(flat_rows)
            if stage == 2:
                data["actions"] = torch.stack(actions)
                data["log_prob"] = torch.stack(log_probs)
                data["values"] = torch.stack(values)
            with torch.no_grad():
                data["last_value"] = policy.value(obs).squeeze(-1)
            return data

        log_stream = (args.output / "training.jsonl").open("a")
        if args.phase in ("ppo", "resume", "warm_start"):
            print(
                "[SCHEDULE] phase=%s stage1_iterations=%d stage2_total=%d "
                "restart_after=%d actor_state_noise=%s action_delay_steps=%d substep_delay=%s "
                "camera_jitter=%s" % (
                    args.phase, iterations_stage1, stage2_iterations, ppo_boundary,
                    args.actor_state_noise, args.action_delay_steps, args.substep_action_delay, args.camera_jitter,
                ), flush=True,
            )
        for iteration in range(1, iterations_stage1 + 1):
            iteration_started = time.monotonic()
            data = rollout(stage=1)
            flat_student = data["student"].flatten(0, 1)
            flat_critic = data["critic"].flatten(0, 1)
            flat_teacher = data["teacher"].flatten(0, 1)
            returns, _ = compute_gae(data["reward"], data["done"],
                                     torch.stack([policy.value(make_observations(data["student"][step],
                                                                                 data["critic"][step])).squeeze(-1).detach()
                                                  for step in range(ROLLOUT_STEPS)]),
                                     data["last_value"])
            bc_loss, value_loss, gradient_norm = update_stage1(policy, optimizer, flat_student, flat_critic,
                                                flat_teacher, returns.flatten(),
                                                batch_size=args.stage1_batch_size, mode=args.mode,
                                                symmetry=args.student_symmetry_augmentation)
            row = {"stage": 1, "iteration": iteration, "bc_loss": bc_loss,
                   "value_loss": value_loss, "mean_reward": data["mean_reward"],
                   "takeover_fraction": data["takeover_fraction"],
                   "action_std": policy.log_std.exp().mean().item(), "gradient_norm": gradient_norm,
                   "mean_ep_len": sum(finished_lengths) / max(len(finished_lengths), 1),
                   "iteration_seconds": time.monotonic() - iteration_started,
                   "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
            if not all(math.isfinite(float(value)) for value in row.values()):
                raise RuntimeError(f"Non-finite Stage 1 metrics: {row}")
            if args.smoke and not torch.isfinite(
                torch.cat((flat_student.flatten(), flat_critic.flatten(), flat_teacher.flatten()))
            ).all():
                raise RuntimeError("Smoke check found non-finite Stage 1 observations or teacher targets")
            log_stream.write(json.dumps(row) + "\n")
            log_stream.flush()
            if getattr(env, "substep_diagnostics", None) is not None and (
                    iteration == 1 or iteration % 10 == 0 or iteration == iterations_stage1):
                env.substep_diagnostics.flush(row["stage"], iteration, args.output)
            if iteration == 1 or iteration % 10 == 0 or iteration == iterations_stage1:
                if diag:
                    diag.flush(row["stage"], iteration)
                print(row, flush=True)

        if args.phase == "distill":
            log_stream.close()
            save_checkpoint(policy, obs, stage=1, iteration=iterations_stage1, name="stage1_final.pt")
            return

        probe = args.mode in ("elev_support", "bev_full") and args.lowspeed_straight_rewards and full
        if probe:
            initial = {"stage": 2, "iteration": start_iteration, **symmetric_flat_probe(lambda x: policy.mean({"student": x}), env.device, args.mode)}
            log_stream.write(json.dumps(initial, allow_nan=False) + "\n")
            log_stream.flush()
            print(initial, flush=True)
        shadow = Shadow(env, teacher, optimizer) if args.field_plant_pd else None
        for iteration in range(start_iteration + 1, stop_iteration + 1):
            log_field = shadow is not None and (iteration <= 20 or iteration % 10 == 0 or iteration == stop_iteration)
            iteration_started = time.monotonic()
            data = rollout(stage=2)
            if audit is not None:
                audit.flush(iteration, iteration == stop_iteration)
            returns, advantages = compute_gae(data["reward"], data["done"], data["values"], data["last_value"])
            flat = lambda key: data[key].flatten(0, 1)
            metrics = update_stage2(policy, optimizer, flat("student"), flat("critic"),
                                    flat("actions"), flat("log_prob"), flat("values"),
                                    advantages.flatten(), returns.flatten(), flat("teacher"), args.mode,
                                    symmetry=args.student_symmetry_augmentation,
                                    flat_env=flat("flat_env") if args.lowspeed_straight_rewards else None,
                                    up_env=up_mask.repeat(ROLLOUT_STEPS) if split_bc else None)
            if probe and (log_field or iteration % 50 == 0 or iteration == stop_iteration or (args.equivariant_actor and iteration == 10)):
                metrics.update(symmetric_flat_probe(lambda x: policy.mean({"student": x}), env.device, args.mode))
            mean_len = sum(finished_lengths) / len(finished_lengths) if finished_lengths else 0.0
            row = {"stage": 2, "iteration": iteration, **metrics,
                   "takeover_fraction": 0.0,
                   "mean_reward": data["mean_reward"], "mean_ep_len": mean_len,
                   "action_std": policy.log_std.exp().mean().item(),
                   "iteration_seconds": time.monotonic() - iteration_started,
                   "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
            if not all(math.isfinite(float(value)) for value in row.values()):
                raise RuntimeError(f"Non-finite Stage 2 metrics: {row}")
            if args.smoke and not torch.isfinite(flat("student")).all():
                raise RuntimeError("Smoke check found non-finite Stage 2 actor observations")
            log_stream.write(json.dumps(row) + "\n")
            log_stream.flush()
            if getattr(env, "substep_diagnostics", None) is not None and (
                    log_field or iteration == start_iteration + 1 or iteration % 10 == 0 or iteration == stop_iteration):
                env.substep_diagnostics.flush(row["stage"], iteration, args.output)
            if log_field:
                shadow.flush(row, args.output)
                if iteration in (20, stop_iteration):
                    shadow.verify(iteration)
            if iteration % args.save_interval == 0 or (iteration == stop_iteration and iteration < stage2_iterations):
                name = f"stage2_{iteration}.pt"
                save_checkpoint(policy, obs, stage=2, iteration=iteration, name=name)
                print(f"[CHECKPOINT] saved {name}", flush=True)
            if iteration == stage2_iterations:
                save_checkpoint(policy, obs, stage=2, iteration=iteration, name="stage2_final.pt")
                print("[CHECKPOINT] saved stage2_final.pt", flush=True)
            if iteration == start_iteration + 1 or iteration % 10 == 0 or iteration == stop_iteration:
                if diag:
                    diag.flush(row["stage"], iteration)
                print(row, flush=True)

        if shadow is not None:
            shadow.close()
        log_stream.close()
        if trace and args.phase == "warm_start":
            check_substep_targets()
    finally:
        env.close()


def save_checkpoint(policy, obs, *, stage, iteration, name):
    if any(not torch.isfinite(parameter).all() for parameter in policy.state_dict().values()):
        raise RuntimeError(f"Refusing to save a checkpoint with non-finite parameters at iteration {iteration}")
    path = args.output / name
    temporary = path.with_suffix(".tmp")
    torch.save({"field_plant_pd": args.field_plant_pd, **field_options, "model": policy.state_dict(), "equivariant_actor": bool(args.equivariant_actor),
                 "equivariant_fpm": bool(args.equivariant_fpm),
                 "joint_limit_rewards": bool(args.joint_limit_rewards),
                 "substep_action_delay": bool(args.substep_action_delay),
                 "action_delay_profile": args.action_delay_profile,
                 "action_delay_jitter": args.action_delay_jitter,
                 "action_delay_max_ms": args.action_delay_max_ms,
                 "joint_speed_penalty": bool(args.joint_speed_penalty),
                 "joint_speed_penalty_weight": args.joint_speed_penalty_weight,
                 "joint_speed_soft_limit_knee": args.joint_speed_soft_limit_knee,
                 "joint_speed_soft_limit_ankle": args.joint_speed_soft_limit_ankle,
                 "joint_speed_penalty_mode": args.joint_speed_penalty_mode,
                 "action_acc_l2_weight": args.action_acc_l2_weight,
                 "actor_encoding": ACTOR_ENCODING, "stage": stage, "iteration": iteration,
                "mode": args.mode, "critic_dim": obs["critic"].shape[-1]}, temporary)
    temporary.replace(path)


try:
    main()
except BaseException:
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
