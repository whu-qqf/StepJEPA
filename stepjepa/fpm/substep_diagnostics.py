"""Low-frequency JSONL diagnostics for the optional delay action term."""
import json
from pathlib import Path
import torch
from fpm.substep_delay import SPEED_LIMITS, request_acceleration_mse


class SubstepDiagnostics:
    def __init__(self, env):
        self.env = env
        self.term = env.action_manager.get_term("joint_pos")
        manager = env.reward_manager
        self.weights = {k: manager.get_term_cfg(k).weight for k in manager.active_terms}
        key = "joint_speed_limit_penalty"
        params = manager.get_term_cfg(key).params if key in self.weights else {}
        self.limits = params.get("soft_limits", SPEED_LIMITS)
        self.mode = params.get("mode", "mean")
        self.feet = self.term._asset.find_bodies(".*ankle_roll.*")[0]
        self.samples = []
        self.previous_moving = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.transition_age = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.episode_over10 = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.completed_episodes = torch.zeros(2, device=env.device, dtype=torch.long)
        self._original_compute = None

    def attach(self):
        manager = self.env.reward_manager
        self._original_compute = manager.compute

        def compute(*args, **kwargs):
            result = self._original_compute(*args, **kwargs)
            self.record()
            return result
        manager.compute = compute

    @torch.no_grad()
    def record(self):
        self.term.reward_substeps()
        d = self.term.get_diagnostics()
        env, term = self.env, self.term
        command = env.command_manager.get_term("base_velocity")
        moving = command.command[:, :2].norm(dim=-1) >= .08
        reset = env.episode_length_buf <= 1
        change = (moving != self.previous_moving) | reset
        self.transition_age = torch.where(change, 0, self.transition_age + 1)
        phase = torch.where(moving, torch.where(self.transition_age < 50, 1, 2),
                            torch.where(self.transition_age < 50, 3, 0))
        flat = command.sampler.flat if hasattr(command, "sampler") else torch.zeros_like(moving)
        group = (~flat).long() * 4 + phase
        self.previous_moving.copy_(moving)
        delta = d["requested_action"] - d["applied_action"]
        first = d["requested_action"] - d["previous_requested_action"]
        vx = term._asset.data.root_lin_vel_b[:, 0]
        feet_z = term._asset.data.body_pos_w[:, self.feet, 2]
        fall = env.termination_manager.get_term("bad_orientation")
        features = torch.stack((d["requested_delay_steps"] * 5, d["effective_delay_steps"] * 5,
            d["actual_action_age_ms"], d["pending_action_count"], delta.square().mean(-1).sqrt(),
            delta.abs().amax(-1), first.square().mean(-1), request_acceleration_mse(term),
            vx, (vx-command.command[:, 0]).abs(), fall, env.termination_manager.dones,
            feet_z.amax(1)-feet_z.amin(1), term.action_history_steps < 3), -1)
        self.episode_over10 |= (d["speed_substeps"].abs() > 10).any((1, 2))
        done = getattr(env.termination_manager, "dones", torch.zeros(env.num_envs, device=env.device, dtype=torch.bool))
        self.completed_episodes[0] += done.sum()
        self.completed_episodes[1] += (done & self.episode_over10).sum()
        self.episode_over10 &= ~done
        self.samples.append((d["speed_substeps"].detach().clone(), features.detach(), group.detach(),
                             env.reward_manager._step_reward.detach().clone()))

    def flush(self, stage, iteration, output_dir=None):
        if not self.samples:
            return
        import numpy as np
        output_dir = Path(output_dir or getattr(self.env.cfg, "log_dir", "."))
        output_dir.mkdir(parents=True, exist_ok=True)
        arrays = [torch.stack([row[i] for row in self.samples]).float().cpu().numpy() for i in range(4)]
        self.samples.clear()
        speed, features, group, rewards = arrays
        base = dict(stage=stage, iteration=iteration)
        d = self.term.get_diagnostics()
        delay = dict(base, **dict(zip(("requested_delay_ms", "effective_delay_ms", "actual_action_age_ms",
            "pending_action_count", "requested_applied_l2", "requested_applied_max",
            "action_first_difference_mse", "action_second_difference_mse"), features.mean((0, 1)).tolist())))
        delay["requested_applied_max"] = float(features[..., 5].max())
        for key in ("delay_histogram", "main_delay_histogram", "application_delay_histogram"):
            delay[key] = d[key].cpu().tolist()
        delay["reset_queue_errors"] = int(d["reset_queue_errors"].sum().item())
        abs_speed = np.abs(speed)
        names = [self.term._asset.joint_names[i] for i in self.term._six_ids.tolist()]
        def summarize(values):
            samples = values.reshape(-1, 6)
            return {"samples_per_joint": len(samples), "p95_rad_s": np.quantile(samples, .95, axis=0).tolist(),
                    "p99_rad_s": np.quantile(samples, .99, axis=0).tolist(),
                    "max_rad_s": samples.max(0).tolist(),
                    "exceed_fraction": {str(t): (samples > t).mean(0).tolist() for t in (8, 9, 10, 12)}}
        per_step = (np.maximum(abs_speed - np.asarray(self.limits), 0) ** 2).sum(-1)
        peak = per_step.max(-1)
        penalty = per_step.mean(-1)
        if self.mode == "mean_max":
            penalty = .5 * penalty + .5 * peak
        over = (abs_speed > 10).any(-1)
        ended = int(features[..., 11].sum())
        falls = int(features[..., 10].sum())
        abs_reward = np.abs(rewards).sum((0, 1), dtype=np.float64)
        if "speed_wall" in self.weights or "feet_stumble" in self.weights or "terrain_swing_clearance" in self.weights:
            base["reward_abs_means"] = dict(zip(self.weights, (abs_reward / (len(rewards)*rewards.shape[1])).tolist()))
        early = features[..., 13] > 0
        if "action_acc_l2" in self.weights:
            acc = rewards[..., self.env.reward_manager.active_terms.index("action_acc_l2")]
            if np.any(acc[early] != 0):
                raise RuntimeError("Nonzero action acceleration during history warmup")
        stats = dict(base, joint_names=names, **summarize(abs_speed),
                     penalty_unweighted=float(penalty.mean()), mode=self.mode, soft_limits=self.limits,
                     mean_cycle_peak_excess_sq=float(peak.mean()), max_cycle_peak_excess_sq=float(peak.max()),
                     cumulative_excess_sq_s=float(per_step.sum() * self.env.physics_dt),
                     any_over10_fraction=float(over.mean()), any_over10_ms=int(over.sum()) * 5,
                     vx_m_s=float(features[..., 8].mean()), vx_mae_m_s=float(features[..., 9].mean()),
                     episodes_ended=ended, falls=falls, fall_rate=falls/ended if ended else None,
                     ankle_height_difference_p95_m=float(np.quantile(features[..., 12], .95)),
                     history_warmup_frames=int(early.sum()), reward_weights=self.weights,
                     reward_abs_fractions=dict(zip(self.weights, (abs_reward/max(abs_reward.sum(), 1e-12)).tolist())),
                     longest_over10_ms=d["over10_max_ms"].amax(0).cpu().tolist(),
                     completed_episodes=self.completed_episodes.cpu().tolist(),
                     active_episode_over10_fraction=self.episode_over10.float().mean().item(),
                     reward_means=dict(zip(self.weights, rewards.mean((0, 1), dtype=np.float64).tolist())),
                     groups={})
        stats["penalty_abs_reward_fraction"] = float(np.abs(rewards[..., self.env.reward_manager.active_terms.index(
            "joint_speed_limit_penalty")]).sum() / max(np.abs(rewards).sum(), 1e-12)) if "joint_speed_limit_penalty" in self.env.reward_manager.active_terms else 0.
        for i in range(8):
            selected = abs_speed[group == i]
            if len(selected):
                stats["groups"][("flat" if i < 4 else "complex") + "_" + ("standing", "starting", "walking", "stopping")[i % 4]] = summarize(selected)
        for filename, row in (("delay_diagnostics.jsonl", delay), ("joint_speed_diagnostics.jsonl", stats)):
            with (Path(output_dir) / filename).open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
