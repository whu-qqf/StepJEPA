"""Read-only statistics at 50 Hz, sampled after physics and before automatic resets."""
import json

import torch

from fpm.straight import BINS


FRAME = ("frames", "samples", "vx", "vx_mae", "vy", "wz", "abs_wz", "action_rms",
         "left_target", "right_target", "left_soft", "right_soft", "left_hard", "right_hard",
         "n1", "vx_1s", "speed_1s", "n2", "vx_2s", "speed_2s", "n25", "vx_2_5s")
SEG = ("segments", "seconds", "yaw_rad", "abs_yaw_rad", "lateral_m", "abs_lateral_m", "terminated",
       "rest_trials", "started", "never_started", "moving_trials", "kept_walking", "self_stopped",
       "censored_before_5s")
CONTROL = ("student", "teacher", "mixed")


def divide(a, b):
    return a / b if b else None


def summarize(keys, values):
    d = dict(zip(keys, values))
    out = {}
    denom = keys[0]
    for k, v in d.items():
        if k in ("segments", "frames", "samples", "n1", "n2", "n25", "rest_trials", "moving_trials",
                 "censored_before_5s"):
            out[k] = int(v)
        else:
            if k in ("vx_1s", "vx_2s", "vx_2_5s", "started", "kept_walking"):
                denom = {"vx_1s":"n1", "vx_2s":"n2", "vx_2_5s":"n25",
                         "started":"rest_trials", "kept_walking":"moving_trials"}[k]
            out[k] = divide(v, d[denom])
    return out


class StraightDiagnostics:
    def __init__(self, env, out):
        assert abs(env.step_dt - .02) < 1e-6
        self.term = env.command_manager.get_term("base_velocity")
        robot = env.scene["robot"]
        self.ankles = [robot.joint_names.index(s + "_ankle_pitch_joint") for s in ("left", "right")]
        self.r = robot.data
        self.out = out
        self.age = torch.zeros_like(self.term.sampler.category)
        self.student = self.age.bool()
        self.was_stop = self.age.bool()
        self.frames = self.age.new_zeros((22, len(FRAME)), dtype=torch.float)
        self.segs = self.frames.new_zeros((33, len(SEG)))
        self.stop = self.frames.new_zeros((22, 4))
        self.teacher_steps = self.age.clone()
        self.yaw = self.age.float()
        self.window = self.age.float()
        self.started = self.age.bool()
        self.stopped = self.age.bool()
        self.prev_heading = self.r.heading_w.clone()
        self.origin = self.r.root_pos_w[:, :2].clone()
        self.h0 = self.prev_heading.clone()
        self.rest = self.age.bool()
        self.moving = self.age.bool()
        self.prev_mean = self.age.float()
        self.last_x = self.age.float()
        self.bad = self.age.bool()
        self.totals = self.frames.new_zeros((11, 2), dtype=torch.float64)
        self.prev_cat = self.age.clone()

    def attach(self, manager):
        original = manager.compute

        def observe_before_reset():
            done = original()
            self.record(done)
            return done

        manager.compute = observe_before_reset

    @torch.no_grad()
    def prepare(self, action, teacher=None):
        self.action = action.detach()
        self.teacher = self.student if teacher is None else teacher.detach().bool().view(-1)
        new = self.age == 0
        r = self.r
        self.origin = torch.where(new[:, None], r.root_pos_w[:, :2], self.origin)
        self.prev_heading = r.heading_w.clone()
        self.h0 = torch.where(new, self.prev_heading, self.h0)
        self.rest = torch.where(new, self.was_stop | (self.prev_mean.abs() < .05), self.rest)
        self.moving = torch.where(new, ~self.rest & (self.prev_mean > self.term.command[:, 0]), self.moving)

    @torch.no_grad()
    def record(self, done):
        r, term = self.r, self.term
        c = term.sampler.category
        key = 2*c + self.teacher.long()
        cmd = term.command
        straight = ((c >= 1) & (c <= 5)) | (c == 9)
        self.bad |= straight & ((cmd[:, 1] != 0) | (cmd[:, 2] != 0))
        self.age += 1
        self.teacher_steps += self.teacher
        a = self.age
        vx, vy = r.root_lin_vel_b[:, :2].unbind(1)
        wz = r.root_ang_vel_b[:, 2]
        speed = torch.hypot(vx, vy)
        n1, n2, n25 = a == 50, a == 100, (a > 100) & (a <= 250)
        q = r.default_joint_pos[:, self.ankles] + .25*self.action[:, self.ankles]

        def outside(limits):
            lo, hi = limits[:, self.ankles].unbind(-1)
            return ((q < lo) | (q > hi)).unbind(1)

        frame = torch.stack((torch.ones_like(vx), a == 1, vx, (vx - cmd[:, 0]).abs(), vy, wz, wz.abs(),
                             self.action.square().mean(1).sqrt(), *q.unbind(1), *outside(r.soft_joint_pos_limits),
                             *outside(r.joint_pos_limits), n1, n1*vx, n1*speed, n2, n2*vx, n2*speed,
                             n25, n25*vx), 1)
        self.frames.index_add_(0, key, frame)
        stand = ((c == 0) | (c == 7)) & (self.prev_cat >= 1) & (self.prev_cat <= 5)
        self.stop.index_add_(0, 2*self.prev_cat + self.teacher.long(),
                             torch.stack((n1, n1*speed, n2, n2*speed), 1)*stand[:, None])

        dh = r.heading_w - self.prev_heading
        self.yaw += torch.atan2(dh.sin(), dh.cos())
        dx, dy = (r.root_pos_w[:, :2] - self.origin).unbind(1)
        lateral = dy*self.h0.cos() - dx*self.h0.sin()
        forward = dx*self.h0.cos() + dy*self.h0.sin()
        second = a % 50 == 0
        self.window += vx
        walking = forward - self.last_x >= .05
        self.started |= second & walking
        self.stopped |= second & ~walking & (a >= 150)
        self.last_x = torch.where(second, forward, self.last_x)
        self.prev_mean = torch.where(second, self.window/50, self.prev_mean)
        end = done | (term.time_left <= .02)
        who = torch.where(self.teacher_steps == a, 1, torch.where(self.teacher_steps == 0, 0, 2))
        rest = self.rest & (a >= 250)
        moving = self.moving & (a >= 250)
        seg = torch.stack((torch.ones_like(vx), a*.02, self.yaw, self.yaw.abs(), lateral, lateral.abs(), done,
                           rest, rest & self.started, rest & ~self.started, moving, moving & ~self.stopped,
                           moving & self.stopped, a < 250), 1)
        self.segs.index_add_(0, 3*c + who, seg*end[:, None])
        self.prev_cat = torch.where(done, 0, torch.where(end, c, self.prev_cat))
        self.was_stop = torch.where(end, done | (c == 0) | (c == 7), self.was_stop)
        self.prev_mean.masked_fill_(done, 0)
        self.window.masked_fill_(second | end, 0)
        for t in (self.age, self.teacher_steps, self.yaw, self.last_x, self.started, self.stopped):
            t.masked_fill_(end, 0)

    def flush(self, stage, iteration):
        if self.bad.any():
            raise RuntimeError("Straight command was overwritten")
        f = self.frames.reshape(11, 2, -1)
        self.totals += f[:, :, :2].sum(1)
        counts = self.totals.cpu()
        groups = {}
        for i, (name, *_) in enumerate(BINS):
            group = counts[:7] if i < 7 else counts[7:]
            frames, samples = counts[i].tolist()
            stop = self.stop[2*i:2*i+2].cpu()
            frames_by = f[i].cpu()
            segs_by = self.segs[3*i:3*i+3].cpu()
            stats = dict(samples=int(samples), frames=int(frames),
                         sample_fraction=divide(samples, group[:, 1].sum().item()),
                         frame_fraction=divide(frames, group[:, 0].sum().item()))
            for j, label in enumerate((*CONTROL, "all")):
                row = summarize(SEG, (segs_by[j] if j < 3 else segs_by.sum(0)).tolist())
                if label != "mixed":
                    row.update(summarize(FRAME, (frames_by[j] if j < 2 else frames_by.sum(0)).tolist()))
                    n, v, m, u = (stop[j] if j < 2 else stop.sum(0)).tolist()
                    row.update(stop_n1=int(n), stop_n2=int(m), stop_speed_1s=divide(v, n), stop_speed_2s=divide(u, m))
                stats[label] = row
            groups[name] = stats
        row = dict(stage=stage, iteration=iteration, flat_envs=self.term.layout["environment_counts"]["flat"],
                   flat_straight_frames=int(counts[1:6, 0].sum()), groups=groups)
        with self.out.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        print("[STRAIGHT] sample/frame %", " ".join(
            f"{k}={v['sample_fraction']*100:.2f}/{v['frame_fraction']*100:.2f}"
            for k, v in groups.items()
            if v["sample_fraction"] is not None and v["frame_fraction"] is not None), flush=True)
        for t in (self.frames, self.segs, self.stop):
            t.zero_()
