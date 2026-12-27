"""Independent float64 CPU replay of measured PhysX input/output in short smoke only."""

import json
from pathlib import Path

import numpy as np
import torch


def verify_targets(env):
    u = env.unwrapped
    t = u.action_manager.get_term("joint_pos")
    cfg = t.cfg
    asset = t._asset
    names = asset.joint_names
    assert names == t._joint_names and float(t._scale) == 0.25
    rows = json.loads(Path(cfg.field_profile).read_bytes())["joints"]
    lo, hi, kp, kd, err, rate, budget = np.array(
        [
            [rows[name][field] for name in names]
            for field in "lo hi kp kd error rate effort".split()
        ]
    )
    env.reset()
    defaults = asset.data.default_joint_pos.cpu().numpy().copy()
    last = defaults.copy()
    delay = np.arange(u.num_envs) % (t._max_substeps + 1)
    t._episode_delay.copy_(torch.as_tensor(delay, device=u.device))
    issued, errors = [], []
    original = u.scene.write_data_to_sim

    def readback():
        nonlocal last
        original()
        q = asset.data.joint_pos.cpu().numpy().astype(float)
        v = asset.data.joint_vel.cpu().numpy().astype(float)
        packet = (len(errors) - delay) // 4
        goal = np.where(
            packet[:, None] < 0,
            defaults,
            np.stack(issued)[packet.clip(min=0), np.arange(len(delay))],
        )
        if cfg.field_position:
            goal = np.clip(goal, lo, hi)
        if cfg.field_envelope:
            goal = np.clip(goal, q - 0.9 * err, q + 0.9 * err)
        if cfg.field_rate:
            goal = np.clip(goal, last - rate * 0.005, last + rate * 0.005)
        if cfg.field_position:
            goal = np.clip(goal, lo, hi)
        if cfg.field_effort:
            low = np.maximum(lo, q + (kd * v - budget) / kp)
            high = np.minimum(hi, q + (kd * v + budget) / kp)
            goal = np.where(low <= high, np.clip(goal, low, high), goal)
        actual = asset.root_physx_view.get_dof_position_targets().cpu().numpy().copy()
        errors.append(float(np.max(np.abs(actual - goal))))
        last = goal

    u.scene.write_data_to_sim = readback
    try:
        for magnitude in (0.72, -0.50, 0.20):
            a = torch.full_like(t.raw_actions, magnitude)
            issued.append((t._offset + a * 0.25).cpu().numpy().copy())
            _, _, dones, _ = env.step(a)
            assert not dones.any()
            assert torch.equal(u.action_manager.action, a)
        assert len(errors) == 12 and max(errors) < 2e-6, errors
        print(
            "[FIELD PHYSX PASS] envs",
            u.num_envs,
            "delays",
            np.unique(delay) * 5,
            "max errors by substep",
            errors,
            flush=True,
        )
    finally:
        u.scene.write_data_to_sim = original
