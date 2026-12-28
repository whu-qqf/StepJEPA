"""Opt-in BEV R2. All distances in m. Only the selected stair bucket gets geometric shaping."""

import torch

# USD longest x capsule in ankle_roll_link, see experiments/f_control/results/audit.md.
CAP = (0.132, 0.0, -0.025)
RADIUS = 0.010
FRONT = CAP[0] + RADIUS
DT = 0.005


def buckets(types, columns, target="pyramid_stairs"):
    return tuple(
        types.new_tensor([n == name for n in columns], dtype=torch.bool)[types]
        for name in ("flat", target)
    )


def parts(flat, up, wf, wc, wu, error, mirror):
    mse = error.square().mean(-1)
    if mirror is not None:
        mse = 0.5 * (mse + mirror.square().mean(-1))
    result = {}
    for key, mask, w in (
        ("flat", flat, wf),
        ("up_stairs", up, wc if wu is None else wu),
        ("other_complex", ~(flat | up), wc),
    ):
        total = (mask * mse).sum()
        result["bc_loss_" + key] = total / mask.sum().clamp_min(1)
        result["bc_term_" + key] = total * w / mse.numel()
        result["bc_weight_" + key + "_actual"] = total.new_tensor(w)
    return result


def extreme(dq, six, gain=4.0):
    # Translate both R1 hinges together, preserving 1.5 rad/s gap and relative weights.
    warn = dq.new_full((dq.shape[-1],), 16.0)
    warn[six[:2]] = 14.0
    from fpm.b_clearance import wall

    return wall(dq, six, warn, warn + 1.5, gain)


def speed_wall(env, red_gain):
    return extreme(
        env.b_cycle.stack(0),
        env.action_manager.get_term("joint_pos")._six_ids,
        red_gain,
    )


def edge(z, offset):
    # Leading toe surface is zero. Allow a small negative distance for overlap.
    diff = z[..., 1:] - z[..., :-1]
    valid = diff.isfinite() & (diff >= 0.05 - 1e-6)
    i = valid.long().argmax(-1, keepdim=True)
    top = z.gather(-1, i + 1).squeeze(-1)
    return valid.any(-1), offset[i.squeeze(-1)] + 0.005, top.nan_to_num()


def landing(td, found, d, margin):
    # Do not punish valid touchdown on the upper tread just behind the lip.
    near = (d < 0.05) & (margin < -0.015)
    window = (d >= 0.08) & (d <= 0.28)
    return torch.where(td & found, torch.where(near, -1.0, 0.08 * window), 0.0)


def clearance(found, d, margin, touch, vx, forward):
    gate = found & (d >= 0) & (d <= 0.23) & ~touch & (vx > 0.05) & (forward > 0.10)
    return torch.where(gate, torch.exp(-((0.06 - margin).relu() / 0.065).square()), 0.0)


def face_force(normal_x, normal_z, local_x, force, valid):
    # Contact normal on the foot opposes travel. Ignore tangential friction entirely.
    use = valid & (normal_x < -0.70) & (normal_z.abs() < 0.5) & (local_x > 0.085)
    return torch.where(use, -normal_x * force.abs(), 0.0).sum(-1)


def penalty(force, toe_v, vx, age):
    blocked = (force > 20) & (toe_v < 0.05) & (vx > 0.15)
    age = torch.where(blocked, age + 1, 0)
    return (force - 20).relu() / 200.0, (age / 20.0).clamp_max(3.0), age


class History:
    def __init__(self, mask):
        self.age = mask.new_zeros((len(mask), 2), dtype=torch.long)
        self.touch = torch.zeros_like(self.age, dtype=torch.bool)
        self.ready = torch.zeros_like(self.touch)

    def advance(self, reset, touch, force, forward, vx):
        valid = self.ready & ~reset[:, None]
        td = valid & touch & ~self.touch
        impulse, block, self.age = penalty(force, forward, vx, self.age * valid)
        self.touch = touch.clone()
        self.ready.fill_(True)
        return td, impulse, block


class Geometry:
    def __init__(self, u, mask):
        from isaacsim.core.simulation_manager import SimulationManager

        sim = SimulationManager.get_physics_sim_view()
        self.views = []
        self.u = u
        types = u.scene.terrain.terrain_types
        columns = u.command_manager.get_term("base_velocity").layout["columns"]
        self.terrain_names = ("pyramid_stairs", "pyramid_stairs_inv")
        self.ids = torch.cat(
            [
                buckets(types, columns, k)[1].nonzero().flatten()
                for k in self.terrain_names
            ]
        )
        self.active = mask[self.ids].nonzero().flatten()
        self.selected = self.ids[self.active]
        assert torch.equal(self.selected, mask.nonzero().flatten())
        self.sizes = [
            int(buckets(types, columns, k)[1].sum()) for k in self.terrain_names
        ]
        self.exposure = torch.zeros(len(self.ids), 4, dtype=torch.long, device=u.device)
        self.history = History(self.ids)
        self.offset = torch.arange(-6, 32, device=u.device) * 0.01
        self.local = self.offset.new_tensor(CAP)
        self.axis = self.offset.new_tensor([1.0, 0.0, 0.0])
        self.values = {}
        self.hit = []
        self.max_contacts = self.offset.new_zeros(())
        for side in ("left", "right"):
            view = sim.create_rigid_contact_view(
                "/World/envs/env_*/Robot/" + side + "_ankle_roll_link",
                filter_patterns=["/World/ground/terrain/mesh"],
                max_contact_data_count=128 * u.num_envs,
            )
            assert view.sensor_count == u.num_envs and view.filter_count == 1
            self.views.append(view)

    @torch.no_grad()
    def sample(self, term, cycle):
        from isaaclab.utils.math import quat_apply, yaw_quat
        from isaaclab.utils.warp import raycast_mesh

        u = self.u
        ids = self.ids
        data = term._asset.data
        feet = cycle.feet
        p = data.body_link_pos_w[:, feet][ids]
        q = data.body_link_quat_w[:, feet][ids]
        heading = quat_apply(
            yaw_quat(data.root_quat_w[ids]), self.axis.expand(len(ids), 3).contiguous()
        )
        a = quat_apply(q, self.axis.expand_as(p).contiguous())
        cap = p + quat_apply(q, self.local.expand_as(p).contiguous())
        toe = cap + RADIUS * heading[:, None]
        vel = data.body_link_lin_vel_w[:, feet][ids] + torch.linalg.cross(
            data.body_ang_vel_w[:, feet][ids], toe - p
        )
        fwd = (vel * heading[:, None]).sum(-1)
        cmd = u.command_manager.get_command("base_velocity")[ids, :1]
        # Sample the actual scanner mesh at 1 cm intervals, avoiding 5 cm grid quantization.
        scan = u.scene["height_scanner"]
        starts = (
            toe[:, :, None] + heading[:, None, None] * self.offset[None, None, :, None]
        )
        starts = starts.reshape(-1, 3)
        starts[:, 2] += 1.0
        direction = torch.zeros_like(starts)
        direction[:, 2] = -1
        z = raycast_mesh(starts, direction, scan.meshes[scan.cfg.mesh_prim_paths[0]])[
            0
        ][:, 2].reshape(len(ids), 2, -1)
        found, dist, top = edge(z, self.offset)
        margin = cap[..., 2] - RADIUS - top
        loads = []
        for side, view in enumerate(self.views):
            f, point, normal, _, counts, starts = view.get_contact_data(dt=DT)
            n = counts.reshape(-1)[ids].long()
            self.max_contacts = torch.maximum(self.max_contacts, n.amax().float())
            # PhysX allocates one shared contact buffer per view. A single
            # body may have more points than the per-body average.
            first = starts.reshape(-1)[ids].long()
            torch._assert_async(
                (
                    (n >= 0) & ((n == 0) | ((first >= 0) & (first + n <= len(point))))
                ).all(),
                "invalid contact range",
            )
            torch._assert_async(counts.sum() < len(point), "contact buffer saturated")
            owner = torch.repeat_interleave(n)
            local_idx = (
                torch.arange(owner.numel(), device=u.device) - (n.cumsum(0) - n)[owner]
            )
            idx = first[owner] + local_idx
            travel = (normal[idx] * heading[owner]).sum(-1)
            local = ((point[idx] - p[owner, side]) * a[owner, side]).sum(-1)
            horizontal = face_force(
                travel[:, None],
                normal[idx, 2:3],
                local[:, None],
                f.flatten()[idx, None],
                torch.ones_like(idx[:, None], dtype=torch.bool),
            )
            loads.append(torch.segment_reduce(horizontal, "sum", lengths=n))
        force = torch.stack(loads, -1)
        touch = cycle.samples[-1][1][ids].norm(dim=-1) > 1.0
        reset = (term.action_history_steps[ids] == 1) & (term._cycle_substep == 1)
        td, imp, block = self.history.advance(reset, touch, force, fwd, cmd)
        if term._cycle_substep == 1:
            self.values.clear()
            self.hit.clear()
        self.hit.append((force[self.active] > 0).any(-1))
        self.exposure.add_(
            torch.stack(
                [
                    (found & (dist >= 0)).any(-1),
                    (found & (dist >= 0) & (cmd > 0.05)).any(-1),
                    (force > 0).any(-1),
                    (force > 20).any(-1),
                ],
                -1,
            )
        )
        for k, val in [
            ("riser_impulse", imp / 4),
            ("toe_blocked", block / 4),
            ("edge_clearance", clearance(found, dist, margin, touch, cmd, fwd) / 4),
            ("toe_landing", landing(td, found, dist, margin)),
        ]:
            self.values[k] = self.values.get(k, 0.0) + val.sum(-1)

    def value(self, name):
        v = self.values[name]
        return v.new_zeros(self.u.num_envs).index_copy_(
            0, self.selected, v[self.active]
        )

    def exposure_counts(self):
        data = self.exposure.cpu().numpy().copy()
        self.exposure.zero_()

        return {
            name: dict(
                zip(
                    (
                        "edge_ticks",
                        "forward_edge_ticks",
                        "contact_ticks",
                        "over20N_ticks",
                    ),
                    data[sum(self.sizes[:i]) : sum(self.sizes[: i + 1])]
                    .sum(0)
                    .tolist(),
                )
            )
            for i, name in enumerate(self.terrain_names)
        }


def riser_impulse(env):
    return env.b_cycle.geometry.value("riser_impulse")


def toe_blocked(env):
    return env.b_cycle.geometry.value("toe_blocked")


def edge_clearance(env):
    return env.b_cycle.geometry.value("edge_clearance")


def toe_landing(env):
    return env.b_cycle.geometry.value("toe_landing")
