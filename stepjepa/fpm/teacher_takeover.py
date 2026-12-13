"""Stateful teacher intervention for batched DAgger rollouts."""
import torch


class TeacherTakeover:
    def __init__(self, num_envs, device, *, enter, release, hold_steps, release_steps, student_fraction):
        self.enter = enter
        self.release = release
        self.hold_steps = hold_steps
        self.release_steps = release_steps
        self.student_fraction = student_fraction
        self.duration = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.stable_steps = torch.zeros_like(self.duration)
        self.student_only = torch.zeros_like(self.duration, dtype=torch.bool)
        self.reset(torch.ones_like(self.student_only))

    def reset(self, done):
        self.duration.masked_fill_(done, 0)
        self.stable_steps.masked_fill_(done, 0)
        self.student_only = torch.where(
            done, torch.rand_like(self.duration, dtype=torch.float32) < self.student_fraction, self.student_only
        )

    def select(self, risk):
        active = self.duration > 0
        self.stable_steps = torch.where(active & (risk <= self.release), self.stable_steps + 1, 0)
        release = (self.duration >= self.hold_steps) & (self.stable_steps >= self.release_steps)
        started = ~active & ~self.student_only & (risk >= self.enter)
        teacher = (active & ~release) | started
        completed_duration = torch.where(active & ~teacher, self.duration, 0)
        self.duration = torch.where(teacher, self.duration + 1, 0)
        return teacher, started, completed_duration
