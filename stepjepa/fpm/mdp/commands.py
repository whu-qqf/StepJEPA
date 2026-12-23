from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    cfg: TurnInPlaceVelocityCommandCfg

    def __init__(self, cfg: TurnInPlaceVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_turning_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        r = torch.empty(len(env_ids), device=self.device)
        self.is_turning_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_turning_envs

    def _update_command(self):
        super()._update_command()
        turning_ids = self.is_turning_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[turning_ids, :2] = 0.0


@configclass
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = TurnInPlaceVelocityCommand
    rel_turning_envs: float = 0.0


class StraightCoverageCommand(TurnInPlaceVelocityCommand):
    def __init__(self, cfg, env):
        from fpm.straight import CoverageSampler, check_layout
        from fpm.terrains.generator import StraightTerrainGenerator

        super().__init__(cfg, env)
        assert not cfg.heading_command and cfg.rel_heading_envs == 0.
        flat, self.layout = check_layout(env.scene.terrain, StraightTerrainGenerator.generated)
        self.sampler = CoverageSampler(flat)
        self.low_speed_rewards = getattr(cfg, "low_speed_rewards", False)
        if self.low_speed_rewards:
            self.seg_age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self.history = torch.zeros((101, self.num_envs, 3), device=self.device)
            self.ids = torch.arange(self.num_envs, device=self.device)
            self.cursor = 0
            self.history_step = -1

    def reset(self, env_ids=None):
        if self.low_speed_rewards:
            if env_ids is None:
                env_ids = self.ids
            self.sampler.last_category[env_ids] = -1
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        self.sampler.resample(self, env_ids, transition=self.low_speed_rewards)
        if self.low_speed_rewards:
            self.seg_age[env_ids] = 0
            robot = self._env.scene["robot"].data
            self.history[self.cursor, env_ids, :2] = robot.root_pos_w[env_ids, :2]
            self.history[self.cursor, env_ids, 2] = robot.heading_w[env_ids]

    @torch.no_grad()
    def straight_drift_terms(self, env):
        if self.history_step != env.common_step_counter:
            self.history_step = env.common_step_counter
            self.cursor = (self.cursor + 1) % 101
            self.seg_age.add_(1)
            robot = env.scene["robot"].data
            now = self.history[self.cursor]
            now[:, :2] = robot.root_pos_w[:, :2]
            now[:, 2] = robot.heading_w
            ref = self.history[(self.cursor - self.seg_age.clamp(max=100)) % 101, self.ids]
            dx, dy, dh = (now - ref).unbind(-1)
            h = ref[:, 2]
            cmd = self.vel_command_b
            valid = (self.seg_age >= 10) & (cmd[:, 0] >= .10) & (cmd[:, 1] == 0.) & (cmd[:, 2] == 0.)
            self.drift = torch.atan2(dh.sin(), dh.cos()), dy*h.cos() - dx*h.sin(), valid
        return self.drift
