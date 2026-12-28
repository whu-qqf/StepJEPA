"""Collect post-integration samples before Isaac resets terminal environments."""

import json
import torch
from fpm.field_drive import Protection


class Riser:
    """Use actual contact points/normal impulses, and independently a USD toe marker."""

    def __init__(self, u, rows):
        from isaacsim.core.simulation_manager import SimulationManager

        sim = SimulationManager.get_physics_sim_view()
        self.views = []
        self.ids = []
        for side in ("left", "right"):
            name = side + "_ankle_roll_link"
            self.ids.append(u.scene["robot"].body_names.index(name))
            view = sim.create_rigid_contact_view(
                "/World/envs/env_*/Robot/" + name,
                filter_patterns=["/World/ground/terrain/mesh"],
                max_contact_data_count=64 * u.num_envs,
            )
            print("contact view", name, view.sensor_count, view.filter_count)
            assert view.sensor_count == u.num_envs and view.filter_count == 1
            self.views.append(view)
        self.origin = u.scene.env_origins.clone()
        self.edge = (
            self.origin[:, 0]
            - 4
            + self.origin.new_tensor(
                [int(r[0][-3:]) / 100 if r[0].startswith("up") else 999 for r in rows]
            )
        )
        self.slots = torch.arange(64, device=u.device)[None]
        self.max_count = self.edge.new_zeros(())
        self.total = torch.zeros((), device=u.device, dtype=torch.long)

    def sample(self, data):
        from isaaclab.utils.math import quat_apply

        pos = data.body_link_pos_w[:, self.ids]
        rot = data.body_link_quat_w[:, self.ids]
        # Centre of the leading spherical cap of the longest capsule.
        toe = pos + quat_apply(
            rot, pos.new_tensor([0.132, 0.0, -0.025]).expand_as(pos).contiguous()
        )
        out = [
            toe[:, :, 0] - self.edge[:, None],
            toe[:, :, 2] - self.origin[:, 2:3] - 0.110,
        ]
        hits, impulses = [], []
        for side, view in enumerate(self.views):
            force, point, normal, _, counts, starts = view.get_contact_data(dt=0.005)
            self.max_count = torch.maximum(self.max_count, counts.amax())
            self.total += counts.sum()
            ids = (starts.long() + self.slots).clamp(0, point.shape[0] - 1)
            point = point[ids]
            nx = normal[ids, 0].abs()
            height = point[:, :, 2] - self.origin[:, 2:3]
            forward = quat_apply(
                rot[:, side],
                pos.new_tensor([1.0, 0.0, 0.0]).expand_as(pos[:, side]).contiguous(),
            )
            local_x = ((point - pos[:, side, None]) * forward[:, None]).sum(-1)
            dx = point[:, :, 0] - self.edge[:, None]
            step = (dx / 0.38).round()
            local_z = height - step * 0.1
            ok = (
                (self.slots < counts)
                & (force.reshape(-1)[ids].abs() > 0)
                & (step >= 0)
                & (step < 4)
                & ((dx - step * 0.38).abs() < 0.012)
                & (nx > 0.7)
                & (local_x > 0.085)
                & (local_z >= -0.005)
                & (local_z <= 0.105)
            )
            horizontal = force.reshape(-1)[ids].abs() * normal[ids, :2].norm(dim=-1)
            impulses.append(
                torch.where(ok & (step == 0), horizontal, 0.0).sum(1) * 0.005
            )
            # Keep one height per foot/face per substep. -1 marks no impact.
            hits.extend(
                [
                    torch.where(ok & (step == 0), local_z, -1.0).amax(1),
                    torch.where(ok, step, -1.0).amax(1),
                ]
            )
        return torch.cat((*out, torch.stack(hits + impulses, 1)), 1)


CHANNELS = (
    "x y yaw vx command pos_clip rate_clip effort_clip pd_fault position speed torque tilt gyro "
    "latched blocked drop hard speed_joint peak_tau valid fall goal delay age_ms "
    "toe_x_l toe_x_r clear_l clear_r hit_l face_l hit_r face_r impulse_l impulse_r "
    "height_mae height_mae_clip rate_lk rate_rk torso_gyro_xy support_points stance_points"
).split()


class Recorder:
    def __init__(self, env, rows, path, steps, contact):
        self.path = path
        self.u = u = env.unwrapped
        self.term = t = env.substep_diagnostics.term
        self.asset = u.scene["robot"]
        self.sparse = any(self.route_name(r[0]) for r in rows)
        names = [s + "_ankle_roll_link" for s in ("left", "right")]
        self.sensor = u.scene["contact_forces"]
        self.ids = [self.sensor.body_names.index(n) for n in names]
        self.feet = [self.asset.body_names.index(n) for n in names]
        self.corners = self.asset.data.root_pos_w.new_tensor(
            [[x, y, -0.033] for x in (-0.044, 0.123) for y in (-0.018, 0.018)]
        )
        self.torso = self.asset.body_names.index("torso_link")
        self.data = self.asset.data
        self.rows = rows
        self.contact = Riser(u, rows) if contact else None
        self.cmd = u.command_manager.get_term("base_velocity")
        self.drive = drive = t.field_drive
        self.cmd.locked.zero_()
        self.profile = torch.tensor([r[1] for r in rows], device=u.device)
        self.strict = torch.tensor([bool(r[3]) for r in rows], device=u.device)
        self.protect = Protection(drive, self.strict)
        drive.configure(True, False, False, True)
        self.origin = self.data.root_pos_w.clone()
        self.active = torch.ones_like(self.strict)
        self.route = torch.tensor(
            [r[0].startswith(("up", "down", "narrow", "concentric")) for r in rows],
            device=u.device,
        )
        self.end = torch.tensor(
            [
                2400
                if r[0].startswith(("straight", "up", "down"))
                else 3200
                if not self.route_name(r[0])
                else 6400
                for r in rows
            ],
            device=u.device,
        )
        self.idx = 0
        self.ticks = steps * 4
        self.records = torch.empty(
            (self.ticks, u.num_envs, len(CHANNELS)), device=u.device
        )
        self.dq = torch.empty((self.ticks, u.num_envs, 29), device=u.device)
        self.clip = torch.empty_like(self.dq, dtype=torch.bool)
        self.delta = torch.zeros(u.num_envs, device=u.device)
        self.height = self.delta
        self.height_clip = self.delta
        self.before = t.queue.applied_sequence.clone()
        self.unsafe = torch.zeros_like(self.strict)
        self.guard_error = torch.zeros((), device=u.device)
        # A failed outgoing PD check must not apply that target even once.
        # Keep the last send for the terminal sample, then stop scoring.
        self.apply = t.apply_actions

        def guarded():
            previous = drive.sent.clone()
            self.apply()
            rejected = self.strict & drive.pd_fault.any(1)
            drive.sent.copy_(torch.where(rejected[:, None], previous, drive.sent))
            self.asset.set_joint_position_target(drive.sent)

        t.apply_actions = guarded
        self.original = u.scene.update

        def sample(dt):
            self.original(dt)
            self.post()

        u.scene.update = sample
        env.substep_diagnostics.record = t.reward_substeps

    @staticmethod
    def route_name(s):
        return s in ("narrow_stepping_stones", "concentric_gaps")

    def scan(self, height, scanner):
        d = scanner.data
        gt = (d.ray_hits_w[..., 2] - d.pos_w[:, 2:3]).reshape(-1, 21, 33)[..., -23:]
        finite = torch.isfinite(gt)

        def mean(diff):
            return torch.where(finite, diff.abs(), 0.0).sum((1, 2)) / finite.sum(
                (1, 2)
            ).clamp(min=1)

        self.height = mean(height - gt)
        self.height_clip = mean(height - gt.clamp(-1.5, 0.5))

    def sole(self, d):
        if not self.sparse:
            return self.delta[:, None].expand(-1, 2)
        from isaaclab.utils.math import quat_apply
        from isaaclab.utils.warp import raycast_mesh

        q = d.body_link_quat_w[:, self.feet, None].expand(-1, -1, 4, -1)
        points = d.body_link_pos_w[:, self.feet, None] + quat_apply(
            q, self.corners.expand(*q.shape[:-1], 3)
        )
        origin = points.reshape(-1, 3).clone()
        origin[:, 2] += 0.2
        direction = torch.zeros_like(origin)
        direction[:, 2] = -1.0
        scan = self.u.scene["height_scanner"]
        hit = raycast_mesh(origin, direction, scan.meshes[scan.cfg.mesh_prim_paths[0]])[
            0
        ]
        gap = points[..., 2] - hit[:, 2].reshape(points.shape[:-1])
        stance = self.sensor.data.net_forces_w[:, self.ids].norm(dim=-1) > 1
        supported = (gap.abs() <= 0.05) & stance[..., None]
        return torch.stack([supported.sum((1, 2)), 4 * stance.sum(1)], 1)

    def post(self):
        i, t, d, drive, p = self.idx, self.term, self.data, self.drive, self.protect
        q, v = d.joint_pos, d.joint_vel
        view = self.asset.root_physx_view
        self.guard_error = torch.maximum(
            self.guard_error,
            (view.get_dof_position_targets() - drive.sent).abs().amax(),
        )
        tau = view.get_dof_projected_joint_forces()
        queue = t.queue
        p.reply(
            queue.applied_target,
            (queue.applied_sequence != self.before) & (queue.applied_sequence >= 0),
            i,
            self.unsafe,
        )
        self.before.copy_(queue.applied_sequence)
        pd = drive.pd_fault.any(1)
        p.hard |= pd
        trip, pos, speed, effort, tilt, gyro = p.feedback(
            q, v, tau, -d.projected_gravity_b[:, 2], d.root_ang_vel_b, i + 1
        )
        self.unsafe = (pos | speed | effort | (v.abs() >= 0.30)).any(1)
        # Protective transition invalidates all old-generation requests. Only
        # a pending, rejected request rolls back raw history, never use sent.
        drop = trip & (queue.due != queue.empty).any(1)
        queue.due.masked_fill_(trip[:, None], queue.empty)
        queue.applied_target.copy_(torch.where(trip[:, None], q, queue.applied_target))
        queue.applied_created.masked_fill_(trip, -1)
        history = self.u.action_manager.action
        history.copy_(torch.where(drop[:, None], t.previous_requested_action, history))
        t.requested_action.copy_(history)
        self.cmd.locked.copy_(p.latched)
        rel = d.root_pos_w - self.origin
        local = d.root_pos_w - self.u.scene.env_origins
        goal = self.route & (
            ((local[:, 0] - self.cmd.goal).square() + local[:, 1].square()) <= 0.4**2
        )
        fall = -d.projected_gravity_b[:, 2] < 0.7648421872844885
        contact = (
            self.contact.sample(d)
            if self.contact
            else self.delta[:, None].expand(-1, 10) - 1.0
        )
        a = (
            rel[:, 0],
            rel[:, 1],
            d.heading_w,
            d.root_lin_vel_b[:, 0],
            self.cmd.command[:, 0],
            drive.position_hit.float().mean(1),
            drive.rate_hit.float().mean(1),
            drive.effort_hit.float().mean(1),
            pd,
            pos.any(1),
            speed.any(1),
            effort.any(1),
            tilt,
            gyro,
            p.latched,
            p.blocked,
            drop,
            p.hard,
            speed.int().argmax(1),
            tau.abs().amax(1),
            self.active,
            fall,
            goal,
            t.effective_delay_steps * 5,
            queue.age_ms,
        )
        self.records[i] = torch.cat(
            (
                torch.stack(a, 1),
                contact,
                self.height[:, None],
                self.height_clip[:, None],
                drive.rate_hit[:, 9:11],
                d.body_ang_vel_w[:, self.torso, :2].norm(dim=-1, keepdim=True),
                self.sole(d),
            ),
            1,
        )
        self.dq[i].copy_(v)
        self.clip[i].copy_(drive.rate_hit)
        self.active &= ~(fall | goal | (i + 1 >= self.end) | (p.hard & self.strict))
        self.idx += 1

    def save(self):
        import numpy as np

        self.u.scene.update = self.original
        self.term.apply_actions = self.apply
        assert self.idx == self.ticks
        errors = self.term.queue.reset_queue_errors.sum().item()
        meta = dict(
            labels=getattr(self, "labels", None),
            rows=self.rows,
            names=self.asset.joint_names,
            channels=CHANNELS,
            reset_errors=errors,
            target_max_error=self.guard_error.item(),
            count=self.idx,
        )
        if self.contact:
            meta.update(
                max_contact_count=self.contact.max_count.item(),
                contacts=self.contact.total.item(),
            )
        print(
            "readback",
            {k: v for k, v in meta.items() if k not in ("names", "rows", "channels")},
        )
        assert errors == 0 and meta["target_max_error"] < 1e-6
        if self.contact:
            assert 0 < meta["max_contact_count"] <= 64 and meta["contacts"] > 0
        for key, x in (("trace", self.records), ("dq", self.dq), ("rate", self.clip)):
            with (self.path / (key + ".npy")).open("wb") as f:
                arr = x.transpose(0, 1).contiguous().cpu().numpy()
                assert np.isfinite(arr).all()
                np.save(f, arr)
        (self.path / "meta.json").write_text(json.dumps(meta))
