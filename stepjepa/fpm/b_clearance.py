"""Opt-in B-chain rewards, adapted from v2/safety.py at 36979317."""

import torch


def bc_parts(flat, flat_weight, complex_weight, error, mirror_error=None):
    """Conditional losses and additive contributions with the original batch denominator."""
    mse = error.square().mean(-1)
    if mirror_error is not None:
        mse = 0.5 * (mse + mirror_error.square().mean(-1))
    assert flat.shape == mse.shape and flat.dtype == torch.bool
    result = {}
    for key, mask, weight in (
        ("flat", flat, flat_weight),
        ("complex", ~flat, complex_weight),
    ):
        total = (mse * mask).sum()
        result["bc_loss_" + key] = total / mask.sum().clamp_min(1)
        result["bc_term_" + key] = total * weight / mse.numel()
        result["bc_weight_" + key + "_actual"] = mse.new_tensor(weight)
    return result


def wall(dq, six, warn=8.5, red=10.0, red_gain=4.0):
    v = dq.abs()
    cost = (v - warn).relu().square() + red_gain * (v - red).relu().square()
    per = 0.5 * (cost.sum(-1) + cost[..., six].sum(-1))
    return 0.5 * (per.mean(1) + per.amax(1))


def stumble(forces):
    h = forces[..., :2].norm(dim=-1)
    return ((h > 20.0) & (h > 2.5 * forces[..., 2].abs())).any(1).float().sum(-1)


def grid(device):
    y, x = torch.meshgrid(
        torch.arange(-10, 11, device=device),
        torch.arange(-16, 17, device=device),
        indexing="ij",
    )
    return torch.stack((x, y), -1).reshape(693, 2) * 0.05


def clearance(toe, z, xy, touch, vx, speed):
    delta = xy - toe[:, :, None, :2]
    valid = (
        (delta[..., 0] >= -0.05)
        & (delta[..., 0] <= 0.20)
        & (delta[..., 1].abs() <= 0.08)
        & z[:, None].isfinite()
    )
    high = z[:, None].masked_fill(~valid, -torch.inf).amax(-1)
    low = z[:, None].masked_fill(~valid, torch.inf).amin(-1)
    goal = (0.04 + high - low).clamp_max(0.12)
    quality = torch.exp(-((goal - (toe[..., 2] - high)).relu() / 0.04).square())
    gate = ~touch & (vx[:, None] > 0.05) & (speed > 0.10) & valid.any(-1)
    return torch.where(gate, quality, 0.0).sum(-1)


class Cycle:
    """Every action overwrites all four slots before rewards, including after partial resets."""

    def __init__(self):
        self.samples = []

    def record(self, index, dq, forces):
        if index == 1:
            self.samples.clear()
        assert index == 1 + len(self.samples) <= 4
        self.samples.append((dq.clone(), forces.clone()))

    def stack(self, index):
        assert len(self.samples) == 4
        return torch.stack([s[index] for s in self.samples], 1)


def install(u, geometry=None):
    t = u.action_manager.get_term("joint_pos")
    cycle = u.b_cycle = Cycle()
    cycle.sensor = u.scene["contact_forces"]
    names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    cycle.ids = [cycle.sensor.body_names.index(n) for n in names]
    cycle.feet = [t._asset.body_names.index(n) for n in names]
    cycle.xy = grid(u.device)
    scan = u.scene["height_scanner"]
    assert scan.cfg.ray_alignment == "yaw"
    torch.testing.assert_close(scan.ray_starts[0, :, :2], cycle.xy, atol=1e-6, rtol=0)
    cycle.local = cycle.xy.new_tensor([0.132, 0.0, -0.035])
    cycle.geometry = geometry
    original = u.scene.update

    def update(dt):
        original(dt)
        if t._cycle_substep:
            cycle.record(
                t._cycle_substep,
                t._asset.data.joint_vel,
                cycle.sensor.data.net_forces_w[:, cycle.ids],
            )

            if geometry is not None:
                geometry.sample(t, cycle)

    u.scene.update = update


def speed_wall(env, warn, red, red_gain):
    return wall(
        env.b_cycle.stack(0),
        env.action_manager.get_term("joint_pos")._six_ids,
        warn,
        red,
        red_gain,
    )


def feet_stumble(env):
    return stumble(env.b_cycle.stack(1))


def terrain_swing_clearance(env):
    from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

    c = env.b_cycle
    d = env.scene["robot"].data
    scan = env.scene["height_scanner"].data
    q = d.body_quat_w[:, c.feet]
    world = d.body_pos_w[:, c.feet] + quat_apply(q, c.local.expand(*q.shape[:-1], 3))
    rel = quat_apply_inverse(
        yaw_quat(scan.quat_w)[:, None].expand_as(q), world - scan.pos_w[:, None]
    )
    toe = torch.cat((rel[..., :2], world[..., 2:]), -1)
    return clearance(
        toe,
        scan.ray_hits_w[..., 2],
        c.xy,
        c.samples[-1][1].norm(dim=-1) > 1.0,
        env.command_manager.get_command("base_velocity")[:, 0],
        d.body_lin_vel_w[:, c.feet, :2].norm(dim=-1),
    )
