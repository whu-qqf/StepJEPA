"""Run the actual delayed action class with an Isaac-free identity PD fixture."""

import importlib.util
import sys
from types import SimpleNamespace
from pathlib import Path

import torch

from fpm.substep_delay import DelayedTargetQueue
from test_field import Q0, drive


def test_single_delay_raw_history_and_reset(monkeypatch):
    class Joint:
        def process_actions(self, a):
            self.raw_actions.copy_(a)
            self.processed_actions = self._offset + self._scale * a

        def reset(self, ids):
            self.raw_actions[ids] = 0

    for name, attrs in [
        ("envs.mdp.actions.joint_actions", dict(JointPositionAction=Joint)),
        ("envs.mdp.actions.actions_cfg", dict(JointPositionActionCfg=object)),
        ("utils", dict(configclass=lambda cls: cls)),
    ]:
        monkeypatch.setitem(sys.modules, "isaaclab." + name, SimpleNamespace(**attrs))
    spec = importlib.util.spec_from_file_location(
        "real_action",
        Path(__file__).resolve().parents[2] / "stepjepa/fpm/mdp/actions.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = module.DelayedJointPositionAction
    q = Q0.repeat(4, 1)
    a = torch.ones_like(q)
    for enabled in (False, True):
        t = cls.__new__(cls)
        t.cfg = SimpleNamespace(
            substep_action_delay=True,
            action_delay_jitter=0.0,
            action_delay_profile="uniform_test",
        )
        t.device = "cpu"
        t.num_envs = 4
        t._max_substeps = 6
        t._offset = q
        t._scale = 0.25
        t._joint_ids = slice(None)
        t._six_ids = [9, 10, 13, 14, 17, 18]
        t._trace_targets = False
        out = []
        t._asset = SimpleNamespace(
            data=SimpleNamespace(joint_pos=q, default_joint_pos=q, joint_vel=q * 0),
            set_joint_position_target=lambda v, **kw: out.append(v.clone()),
        )
        t.queue = DelayedTargetQueue(q)
        t.field_drive = drive() if enabled else None
        t.monitor = module.SubstepVelocityMonitor(4, t.device)
        for name in "requested_action previous_requested_action previous_previous_requested_action raw_actions applied_action previous_applied_action".split():
            setattr(t, name, torch.zeros_like(q))
        for (
            name
        ) in "action_history_steps requested_delay_steps effective_delay_steps".split():
            setattr(t, name, torch.zeros(4, dtype=torch.long))
        t._episode_delay = torch.tensor([0, 1, 2, 5])
        t._main_hist = torch.zeros(7, dtype=torch.long)
        t._delay_hist = t._main_hist.clone()
        for i in range(8):
            if i % 4 == 0:
                t.process_actions(a if i == 0 else -a)
            t.apply_actions()
            if enabled:
                elapsed = (i - t._episode_delay + 1).clamp(min=0)
                if i < 4:
                    torch.testing.assert_close(out[-1][:, 9], q[:, 9] + 0.06 * elapsed)
                elif i == 5:
                    torch.testing.assert_close(out[-1][3, 9], q[3, 9] + 0.06)
            else:
                expected = torch.where(
                    (i >= t._episode_delay[:, None] + 4),
                    q - 0.25,
                    torch.where((i >= t._episode_delay[:, None]), q + 0.25, q),
                )
                assert torch.equal(out[-1], expected)
        assert torch.equal(t.previous_requested_action, a) and torch.equal(
            t.requested_action, -a
        )
        t.reset(torch.tensor([0, 3]))
        assert t.action_history_steps.tolist() == [0, 2, 2, 0]
        assert not t.requested_action[[0, 3]].any()
        assert torch.equal(t.queue.applied_target[[0, 3]], q[[0, 3]])
        if enabled:
            assert torch.equal(t.field_drive.sent[[0, 3]], q[[0, 3]])
            assert torch.equal(t.field_drive.sent[1:3], out[-1][1:3])
