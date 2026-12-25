from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass

from fpm.substep_delay import DelayedTargetQueue, ORIN_V1, SubstepVelocityMonitor


class DelayedJointPositionAction(JointPositionAction):
    """Delay position targets while retaining the original implicit PD actuators."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if float(env.physics_dt) != .005 or int(env.cfg.decimation) != 4:
            raise ValueError("Substep monitoring requires physics_dt=.005 and decimation=4")
        if cfg.action_delay_max_ms % 5 or not 0 <= cfg.action_delay_max_ms <= 30:
            raise ValueError("Maximum delay must be 0..30 ms in multiples of 5 ms")
        if cfg.action_delay_profile not in ("orin_v1", "uniform_test"):
            raise ValueError(f"Unknown delay profile {cfg.action_delay_profile}")
        if not 0 <= cfg.action_delay_jitter <= 1:
            raise ValueError("Jitter probability must be in [0, 1]")
        self._max_substeps = int(cfg.action_delay_max_ms / 5)
        self.queue = DelayedTargetQueue(self._asset.data.default_joint_pos[:, self._joint_ids], self._max_substeps)
        self._probabilities = torch.tensor(ORIN_V1, device=self.device)
        self._episode_delay = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.requested_delay_steps = torch.zeros_like(self._episode_delay)
        self.effective_delay_steps = torch.zeros_like(self._episode_delay)
        self.requested_action = torch.zeros_like(self.raw_actions)
        self.previous_requested_action = torch.zeros_like(self.raw_actions)
        self.previous_previous_requested_action = torch.zeros_like(self.raw_actions)
        self.applied_action = torch.zeros_like(self.raw_actions)
        self.previous_applied_action = torch.zeros_like(self.raw_actions)
        self._six_names = ("left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint",
                           "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint")
        self._six_ids = torch.tensor([self._asset.joint_names.index(name) for name in self._six_names],
                                      device=self.device)
        self.monitor = SubstepVelocityMonitor(self.num_envs, self.device)
        self._trace_targets = False
        self._target_trace = []
        self._cycle_substep = 0
        self._main_hist = torch.zeros(7, device=self.device, dtype=torch.long)
        self._delay_hist = torch.zeros_like(self._main_hist)
        self._substep_action_delta_l2 = torch.zeros(self.num_envs, 4, device=self.device)
        self._substep_action_delta_max = torch.zeros_like(self._substep_action_delta_l2)

    def _sync_max_substeps(self):
        max_ms = float(self.cfg.action_delay_max_ms)
        if max_ms % 5 or not 0 <= max_ms <= 30:
            raise ValueError("Maximum delay must be 0..30 ms in multiples of 5 ms")
        max_substeps = int(max_ms / 5)
        if max_substeps != self._max_substeps:
            self._max_substeps = max_substeps
            self.queue.set_max_substeps(max_substeps)

    def process_actions(self, actions):
        self.monitor.begin()
        self._cycle_substep = 0
        self._sync_max_substeps()
        # WYS randomizes default_joint_pos after ActionManager construction.
        # Refresh the zero-action offset so the reset-held target and action=0
        # remain on the same episode pose.
        if self.cfg.use_default_offset:
            self._offset.copy_(self._asset.data.default_joint_pos[:, self._joint_ids])
        self._substep_action_delta_l2.zero_()
        self._substep_action_delta_max.zero_()
        self.previous_previous_requested_action.copy_(self.previous_requested_action)
        self.previous_requested_action.copy_(self.requested_action)
        self.previous_applied_action.copy_(self.applied_action)
        super().process_actions(actions)
        self.requested_action.copy_(self.raw_actions)
        if self.cfg.substep_action_delay:
            jitter = torch.rand(self.num_envs, device=self.device) < self.cfg.action_delay_jitter
            direction = torch.randint(0, 2, (self.num_envs,), device=self.device) * 2 - 1
            delay = (self._episode_delay + jitter * direction).clamp(0, self._max_substeps)
            self.requested_delay_steps.copy_(self._episode_delay)
            self.effective_delay_steps.copy_(delay)
            self.queue.enqueue(self.processed_actions, delay)
            ones = torch.ones_like(delay)
            self._main_hist.index_add_(0, self._episode_delay, ones)
            self._delay_hist.index_add_(0, delay, ones)

    def apply_actions(self):
        # Calls 2..4 precede integration and observe dq after integrations 1..3.
        self.monitor.before_substep(self._cycle_substep, self._asset.data.joint_vel[:, self._six_ids])
        self._cycle_substep += 1
        if self.cfg.substep_action_delay:
            target = self.queue.advance()
            self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
            self.applied_action.copy_((target - self._offset) / self._scale)
            if self._trace_targets:
                actual = self._asset.data.joint_pos_target[:, self._joint_ids]
                torch.testing.assert_close(actual, target, rtol=0., atol=1e-7)
                self._target_trace.append(actual.detach().clone())
        else:
            super().apply_actions()
            self.applied_action.copy_(self.raw_actions)
        delta = self.requested_action - self.applied_action
        self._substep_action_delta_l2[:, self._cycle_substep - 1] = delta.square().mean(-1).sqrt()
        self._substep_action_delta_max[:, self._cycle_substep - 1] = delta.abs().amax(-1)

    def reward_substeps(self):
        return self.monitor.finish(self._asset.data.joint_vel[:, self._six_ids])

    def reset(self, env_ids=None):
        self._sync_max_substeps()
        ids = slice(None) if env_ids is None else env_ids
        super().reset(ids)
        defaults = self._asset.data.default_joint_pos[ids][:, self._joint_ids]
        self.queue.reset(ids, defaults)
        self.monitor.reset(ids)
        count = defaults.shape[0]
        if self.cfg.substep_action_delay:
            if self.cfg.action_delay_profile == "orin_v1":
                delay = torch.multinomial(self._probabilities, count, replacement=True).clamp_max(self._max_substeps)
            else:
                delay = torch.randint(self._max_substeps + 1, (count,), device=self.device)
            self._episode_delay[ids] = delay
            self.requested_delay_steps[ids] = delay
        self.effective_delay_steps[ids] = 0
        if self.cfg.use_default_offset:
            self._offset[ids].copy_(defaults)
        for value in (self.requested_action, self.previous_requested_action,
                      self.previous_previous_requested_action, self.applied_action, self.previous_applied_action):
            value[ids] = 0

    def get_diagnostics(self):
        return dict(requested_delay_steps=self.requested_delay_steps,
                    effective_delay_steps=self.effective_delay_steps,
                    pending_action_count=self.queue.pending_count,
                    actual_action_age_ms=self.queue.age_ms,
                    reset_queue_errors=self.queue.reset_queue_errors,
                    requested_action=self.requested_action,
                    applied_action=self.applied_action,
                    previous_requested_action=self.previous_requested_action,
                    previous_previous_requested_action=self.previous_previous_requested_action,
                    previous_applied_action=self.previous_applied_action,
                    speed_substeps=self.monitor.samples,
                    substep_action_delta_l2=self._substep_action_delta_l2,
                    substep_action_delta_max=self._substep_action_delta_max,
                    delay_histogram=self._delay_hist,
                    main_delay_histogram=self._main_hist,
                    application_delay_histogram=self.queue.applied_delay_histogram,
                    over10_max_ms=self.monitor.longest[None] * 5)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    substep_action_delay: bool = False
    action_delay_profile: str = "orin_v1"
    action_delay_jitter: float = .10
    action_delay_max_ms: float = 30.
