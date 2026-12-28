"""Opt-in F1 plant setup and passive, post-integration telemetry."""

import json
import re
import math
import torch
from fpm.field_drive import profile


def nominal_gains(actuators, path):
    # Change the nominal plant before the existing WYS startup randomization.
    joints = profile(path)["joints"]
    groups = []
    for actuator in actuators.values():
        names = [
            n
            for n in joints
            if any(re.fullmatch(r, n) for r in actuator.joint_names_expr)
        ]
        actuator.stiffness = {n: joints[n]["kp"] for n in names}
        actuator.damping = {n: joints[n]["kd"] for n in names}
        groups.extend(names)
    if len(groups) != 29 or set(groups) != set(joints):
        raise ValueError("Expected exactly one actuator per field joint")


def check_plant(env):
    t = env.substep_diagnostics.term
    p, asset = t.field_drive, t._asset
    assert asset.joint_names == t._joint_names and float(t._scale) == 0.25
    assert (p.increment - 0.06).abs().max() < 1e-7 and (p.speed == 10).all()
    view = asset.root_physx_view
    for nominal, live, read in (
        (p.kp, asset.data.joint_stiffness, view.get_dof_stiffnesses()),
        (p.kd, asset.data.joint_damping, view.get_dof_dampings()),
    ):
        torch.testing.assert_close(read.cpu(), live.cpu(), rtol=0, atol=1e-5)
        ratio = read.cpu() / nominal.cpu()
        assert ratio.min() >= 0.94999 and ratio.max() <= 1.05001
        print(
            "[F1 PD readback] WYS factors",
            ratio.min().item(),
            ratio.max().item(),
            flush=True,
        )


class Shadow:
    """Never changes commands, the target queue, or the original action history."""

    def __init__(self, env, teacher, optimizer):
        self.env = u = env.unwrapped
        self.t = env.substep_diagnostics.term
        self.cmd = u.command_manager.get_term("base_velocity")
        stairs = [
            name.startswith("pyramid_stairs") for name in self.cmd.layout["columns"]
        ]
        self.stairs = torch.tensor(stairs, device=u.device)[
            u.scene.terrain.terrain_types
        ]
        self.sensor = u.scene["contact_forces"]
        names = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.feet = [self.t._asset.body_names.index(n) for n in names]
        self.ids = [self.sensor.body_names.index(n) for n in names]
        self.clock = 0
        self.moving = torch.zeros_like(self.stairs)
        self.start = torch.full_like(self.stairs, -1000, dtype=torch.long)
        self.hit = torch.full_like(self.start, -1)
        self.knee = self.hit.clone()
        self.samples = []
        self.original = u.scene.update
        u.scene.update = self.update
        self.frozen = []
        opt_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        modules = [teacher.__self__, env.bev_model]
        self.has_fpm = getattr(env, "_eq_fpm", None) is not None
        if getattr(env, "_eq_fpm", None) is not None:
            modules.append(env._eq_fpm.base_fpm)
        for module in modules:
            params = list(module.parameters())
            assert params and not any(id(p) in opt_ids for p in params)
            self.frozen.extend((p, p.detach().clone()) for p in params)

    @torch.no_grad()
    def update(self, dt):
        self.original(dt)
        t = self.t
        d = t._asset.data
        p = t.field_drive
        self.clock += 1
        if t._cycle_substep == 1:
            reset = t.action_history_steps == 1
            moving = self.cmd.command[:, :2].norm(dim=-1) >= 0.08
            self.start.masked_fill_(moving & (~self.moving | reset), self.clock)
            self.moving.copy_(moving)
            self.hit.masked_fill_(reset, -1)
            self.knee.masked_fill_(reset, -1)
        early = self.moving & (self.clock - self.start < 200)
        v = d.joint_vel.abs()
        speed = (v > p.speed).any(1)
        six = v[:, t._six_ids] > 10
        knee = six[:, :2].any(1)
        ankle = six[:, 2:].any(1)
        pos = ((d.joint_pos < p.lo - 0.01) | (d.joint_pos > p.hi + 0.01)).any(1)
        torque = (
            t._asset.root_physx_view.get_dof_projected_joint_forces().abs() > p.effort
        ).any(1)
        hard = (
            (-d.projected_gravity_b[:, 2] < math.cos(p.tilt))
            | (d.root_ang_vel_b.norm(dim=-1) > p.gyro)
            | (d.joint_pos.abs() > 6).any(1)
            | p.pd_fault.any(1)
        )
        force = self.sensor.data.net_forces_w[:, self.ids]
        horiz = force[:, :, :2].norm(dim=-1)
        contact = force[:, :, 2].abs() > 10
        slip = d.body_lin_vel_w[:, self.feet, :2].norm(dim=-1)
        proxy = self.stairs & ((horiz > 20) & (horiz > force[:, :, 2].abs())).any(1)
        new_hit = proxy & (self.hit < 0)
        new_knee = knee & (self.knee < 0)
        self.hit.masked_fill_(new_hit, self.clock)
        self.knee.masked_fill_(new_knee, self.clock)
        pair = (new_hit | new_knee) & (self.hit >= 0) & (self.knee >= 0)
        delta = (t.requested_action - t.applied_action).abs()
        values = (
            early,
            early & speed,
            early & ankle,
            early & knee,
            proxy,
            pair,
            (self.knee - self.hit) * pair * 5,
            p.position_hit.float().mean(1),
            p.rate_hit.float().mean(1),
            p.effort_hit.float().mean(1),
            delta.square().mean(1),
            delta.amax(1),
            speed,
            pos,
            torque,
            hard,
            speed | pos | torque | hard,
            *force.norm(dim=-1).unbind(1),
            *contact.unbind(1),
            *(slip * contact).unbind(1),
        )
        self.samples.append(torch.stack(values, dim=1))

    def flush(self, row, path):
        import numpy as np

        x = torch.stack(self.samples).cpu().numpy()
        self.samples.clear()
        assert np.isfinite(x).all()
        any_env = (x[:, :, :6] != 0).any(0).sum(0)
        n = int(any_env[0])
        pairs = int(x[:, :, 5].sum())
        mean = x.mean((0, 1), dtype=np.float64)
        output = dict(
            row,
            ticks=len(x),
            start_exposed=n,
            start_any=int(any_env[1]),
            start_ankle=int(any_env[2]),
            start_knee=int(any_env[3]),
            start_over10_fraction=float(any_env[1] / n) if n else None,
            stair_proxy_envs=int(any_env[4]),
            stair_envs=int(self.stairs.sum()),
            first_pairs=pairs,
            knee_minus_proxy_ms=float(x[:, :, 6].sum() / pairs) if pairs else None,
            position_clip=mean[7],
            rate_clip=mean[8],
            effort_clip=mean[9],
            request_sent_rms=math.sqrt(mean[10]),
            request_sent_max=float(x[:, :, 11].max()),
            speed=mean[12],
            position=mean[13],
            torque=mean[14],
            hard=mean[15],
            shadow_trip=mean[16],
            foot_force_N=mean[17:19].tolist(),
            contact_slip_m_s=(mean[21:23] / mean[19:21].clip(min=1e-12)).tolist(),
        )
        with (path / "field.jsonl").open("a") as stream:
            print(json.dumps(output, allow_nan=False), file=stream)

    def verify(self, iteration):
        assert all(torch.equal(p, v) for p, v in self.frozen)
        print("[F1 frozen PASS] Teacher FPM BEV" if self.has_fpm else "[frozen PASS] Teacher BEV", iteration, flush=True)

    def close(self):
        self.env.scene.update = self.original
