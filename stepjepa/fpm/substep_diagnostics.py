"""Low-frequency JSONL diagnostics for the optional delay action term."""
import json
import math
from pathlib import Path
import torch


def clean_nonfinite(value, paths=None, path=""):
    """Make diagnostic rows strict-JSON-safe while retaining an anomaly count."""
    if paths is None:
        paths = []
    if isinstance(value, dict):
        return {key: clean_nonfinite(item, paths, f"{path}.{key}" if path else str(key))
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_nonfinite(item, paths, path) for item in value]
    if isinstance(value, (float, int)) and not isinstance(value, bool) and not math.isfinite(float(value)):
        paths.append(path)
        return None
    return value


class SubstepDiagnostics:
    def __init__(self, env):
        self.env = env
        self.term = env.action_manager.get_term("joint_pos")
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
        second = first - d["previous_requested_action"] + d["previous_previous_requested_action"]
        features = torch.stack((d["requested_delay_steps"] * 5, d["effective_delay_steps"] * 5,
            d["actual_action_age_ms"], d["pending_action_count"], delta.square().mean(-1).sqrt(),
            delta.abs().amax(-1), first.square().mean(-1), second.square().mean(-1),
            d["substep_action_delta_l2"].mean(-1), d["substep_action_delta_max"].amax(-1)), -1)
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
            "action_first_difference_mse", "action_second_difference_mse",
            "substep_requested_applied_l2_mean", "substep_requested_applied_max"),
            features.mean((0, 1)).tolist())))
        delay["requested_applied_max"] = float(features[..., 5].max())
        delay["substep_requested_applied_max"] = float(features[..., 9].max())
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
        limits = np.array([9, 9, 8.5, 8.5, 8.5, 8.5])
        unweighted = np.maximum(abs_speed - limits, 0) ** 2
        stats = dict(base, joint_names=names, **summarize(abs_speed),
                     penalty_unweighted=float(unweighted.sum(-1).mean()),
                     longest_over10_ms=d["over10_max_ms"].amax(0).cpu().tolist(),
                     completed_episodes=self.completed_episodes.cpu().tolist(),
                     active_episode_over10_fraction=self.episode_over10.float().mean().item(),
                     reward_means=dict(zip(self.env.reward_manager.active_terms, rewards.mean((0, 1)).tolist())),
                     groups={})
        stats["penalty_abs_reward_fraction"] = float(np.abs(rewards[..., self.env.reward_manager.active_terms.index(
            "joint_speed_limit_penalty")]).sum() / max(np.abs(rewards).sum(), 1e-12)) if "joint_speed_limit_penalty" in self.env.reward_manager.active_terms else 0.
        for i in range(8):
            selected = abs_speed[group == i]
            if len(selected):
                stats["groups"][("flat" if i < 4 else "complex") + "_" + ("standing", "starting", "walking", "stopping")[i % 4]] = summarize(selected)
        for filename, row in (("delay_diagnostics.jsonl", delay), ("joint_speed_diagnostics.jsonl", stats)):
            nonfinite = []
            row = clean_nonfinite(row, nonfinite)
            row["diagnostic_nonfinite_count"] = len(nonfinite)
            with (Path(output_dir) / filename).open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
