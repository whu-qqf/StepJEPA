"""Tensor-only scheduling and four-substep velocity sampling."""
import torch

ORIN_V1 = (.05, .55, .30, .07, .03, 0., 0.)
SPEED_LIMITS = (9., 9., 8.5, 8.5, 8.5, 8.5)


def speed_limit_penalty(samples, soft_limits=SPEED_LIMITS, mode="mean"):
    """Sum mirrored pairs first, then aggregate the per-substep six-axis sums."""
    excess = torch.relu(samples.abs() - samples.new_tensor(soft_limits)).square()
    per_step = excess.unflatten(-1, (3, 2)).sum(-1).sum(-1)
    mean = per_step.mean(-1)
    if mode == "mean":
        return mean
    if mode == "mean_max":
        return .5 * mean + .5 * per_step.amax(-1)
    raise ValueError(f"Unknown joint speed penalty mode: {mode}")


def request_acceleration_mse(term):
    delta = term.requested_action - 2 * term.previous_requested_action + term.previous_previous_requested_action
    return torch.where(term.action_history_steps >= 3, delta.square().mean(1), 0.)


class DelayedTargetQueue:
    """Timestamps denote the beginning of each 5 ms integration interval."""

    def __init__(self, defaults, max_substeps=6):
        self.num_envs, self.action_dim = defaults.shape
        self.max_substeps = max_substeps
        self.now = 0
        self.sequence = 0
        self.capacity = max_substeps // 4 + 3
        self.empty = torch.iinfo(torch.int64).max
        self.due = torch.full((self.num_envs, self.capacity), self.empty,
                              device=defaults.device, dtype=torch.long)
        self.seq = torch.full_like(self.due, -1)
        self.created = torch.full_like(self.due, -1)
        self.targets = defaults[:, None].expand(-1, self.capacity, -1).clone()
        self.applied_target = defaults.clone()
        self.applied_sequence = torch.full_like(self.due[:, 0], -1)
        self.applied_created = torch.full_like(self.applied_sequence, -1)
        self.write_slot = 0
        self.applied_delay_histogram = torch.zeros(max_substeps + 1, device=defaults.device, dtype=torch.long)
        self.reset_queue_errors = torch.zeros_like(self.applied_sequence)

    def enqueue(self, target, delay):
        slot = self.write_slot
        self.sequence += 1
        self.targets[:, slot].copy_(target)
        self.due[:, slot] = self.now + delay
        self.created[:, slot] = self.now
        self.seq[:, slot] = self.sequence
        self.write_slot = (slot + 1) % self.capacity

    def advance(self):
        eligible = (self.due <= self.now) & (self.seq > self.applied_sequence[:, None])
        generation, slot = torch.where(eligible, self.seq, -1).max(dim=1)
        use = generation >= 0
        candidate = self.targets.gather(1, slot[:, None, None].expand(-1, 1, self.action_dim)).squeeze(1)
        created = self.created.gather(1, slot[:, None]).squeeze(1)
        self.applied_target.copy_(torch.where(use[:, None], candidate, self.applied_target))
        self.applied_sequence.copy_(torch.where(use, generation, self.applied_sequence))
        self.applied_created.copy_(torch.where(use, created, self.applied_created))
        age = (self.now - created).clamp(0, self.max_substeps)
        self.applied_delay_histogram.index_add_(0, age, use.long())
        self.due.masked_fill_(self.seq <= self.applied_sequence[:, None], self.empty)
        self.now += 1
        return self.applied_target

    def reset(self, ids, defaults):
        self.due[ids] = self.empty
        self.seq[ids] = -1
        self.created[ids] = -1
        self.targets[ids] = defaults[:, None]
        self.applied_target[ids] = defaults
        self.applied_sequence[ids] = -1
        self.applied_created[ids] = -1
        post_error = (self.due[ids] != self.empty).any(1) | (self.applied_target[ids] != defaults).any(1)
        self.reset_queue_errors[ids] += post_error.long()

    @property
    def pending_count(self):
        return (self.due != self.empty).sum(1)

    @property
    def age_ms(self):
        return torch.where(self.applied_created >= 0, (self.now - 1 - self.applied_created) * 5, 0)


class SubstepVelocityMonitor:
    def __init__(self, num_envs, device):
        self.samples = torch.zeros(num_envs, 4, 6, device=device)
        self.streak = torch.zeros(num_envs, 6, device=device, dtype=torch.long)
        self.longest = torch.zeros(6, device=device, dtype=torch.long)
        self.completed = False

    def begin(self):
        self.completed = False

    def before_substep(self, index, velocity):
        if index > 0:
            self.samples[:, index - 1].copy_(velocity)

    def finish(self, velocity):
        if not self.completed:
            self.samples[:, 3].copy_(velocity)
            for index in range(4):
                self.streak = torch.where(self.samples[:, index].abs() > 10, self.streak + 1, 0)
                torch.maximum(self.longest, self.streak.amax(0), out=self.longest)
            self.completed = True
        return self.samples

    def reset(self, ids):
        self.samples[ids] = 0
        self.streak[ids] = 0
