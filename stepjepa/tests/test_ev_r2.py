from types import SimpleNamespace as NS
import torch
from fpm.substep_delay import (DelayedTargetQueue, SubstepVelocityMonitor, SPEED_LIMITS,
                              speed_limit_penalty, request_acceleration_mse)
from test_f2 import extract, root


def test_e0_bit_exact():
    x = torch.randn(257, 4, 6) * 11
    ref = torch.relu(x.abs() - x.new_tensor([9., 9., 8.5, 8.5, 8.5, 8.5])).square()
    assert torch.equal(speed_limit_penalty(x), ref.reshape(-1, 4, 3, 2).sum(-1).sum(-1).mean(-1))


def test_peak_after_joint_sum_and_mirror():
    x = torch.zeros(1, 4, 6)
    x[0, 1, :2] = torch.tensor([-10.5, 9.5])
    x[0, 2, 5] = 11.5
    limits = (8.5,) * 6
    for y in (x, -x[..., [1, 0, 3, 2, 5, 4]], x.repeat_interleave(3, dim=1)):
        assert speed_limit_penalty(y, limits, "mean_max").item() == .5 * (14/4 + 9)
    x.zero_()
    x[0, 0, 1] = 9.5
    assert speed_limit_penalty(x, limits, "mean_max").item() == .625


def test_action_history_async_reset():
    class Parent:
        def __init__(self, cfg, env):
            self.cfg, self.num_envs, self.device = cfg, 2, "cpu"
            self.raw_actions = torch.zeros(2, 29)
            self._joint_ids = slice(None)
            self._asset = NS(data=NS(default_joint_pos=torch.ones_like(self.raw_actions)),
                             joint_names=[side+"_"+j+"_joint" for j in ("knee","ankle_pitch","ankle_roll")
                                          for side in ("left","right")])

        def process_actions(self, x):
            self.raw_actions.copy_(x)
            self.processed_actions = 1 + .25 * x

        def reset(self, ids):
            self.raw_actions[ids] = 0

    cls = extract(root/"fpm/mdp/actions.py", ["DelayedJointPositionAction"],
                  JointPositionAction=Parent, DelayedTargetQueue=DelayedTargetQueue,
                  SubstepVelocityMonitor=SubstepVelocityMonitor, ORIN_V1=(1.,)).DelayedJointPositionAction
    term = cls(NS(action_delay_max_ms=30, action_delay_profile="orin_v1", action_delay_jitter=0.,
                  substep_action_delay=True), NS(physics_dt=.005, cfg=NS(decimation=4)))
    reward = extract(root/"fpm/mdp/rewards.py", ["action_acc_l2"],
                     request_acceleration_mse=request_acceleration_mse).action_acc_l2
    env = NS(action_manager=NS(get_term=lambda key: term))
    term.reset()
    pattern = torch.arange(29).float()[None, :].expand(2, -1)
    for step, a in enumerate([1., 3., 8., 13., 19., 27.]):
        if step == 2:
            term.reset(torch.tensor([0]))
        term.process_actions(pattern*a)
        expected = torch.tensor([[0,0], [0,0], [0,3], [0,0], [1,1], [2,2]])[step]
        assert torch.equal(reward(env), (pattern * expected[:, None]).square().mean(1))
        assert term.action_history_steps.tolist() == [step+1 if step<2 else step-1, step+1]
    term.reset()
    assert torch.equal(reward(env), torch.zeros(2))
