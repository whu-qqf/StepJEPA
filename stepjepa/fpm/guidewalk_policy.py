"""Un-gated actor with an optional eight-frame visual stem and privileged critic."""

import math

import torch
from torch import nn
from torch.distributions import Normal


class GuideWalkActorCritic(nn.Module):
    def __init__(self, mode, actor_obs_dim, critic_obs_dim, num_actions, action_std=.225, equivariant_actor: bool = False):
        super().__init__()
        if mode not in ("elev_support", "elev_only", "depth8_only", "bev_full"):
            raise ValueError(f"Unsupported GuideWalk mode {mode!r}")
        expected = {"bev_full": 1065, "elev_support": 299, "elev_only": 201, "depth8_only": 99 + 8 * 18 * 32}[mode]
        if actor_obs_dim != expected:
            raise ValueError(f"{mode} expects {expected} observation values, received {actor_obs_dim}")
        self.mode = mode
        self.equivariant_actor = equivariant_actor
        if equivariant_actor:
            from .student_symmetry import ActorMirror
            self.mirror = ActorMirror(mode, actor_obs_dim)
        self.depth_encoder = None
        actor_features = actor_obs_dim
        if mode == "depth8_only":
            self.depth_encoder = nn.Sequential(
                nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten(), nn.Linear(32 * 5 * 8, 102), nn.ELU(),
            )
            actor_features = 201
        elif mode == "bev_full":
            self.bev_encoder = nn.Sequential(
                nn.Conv2d(2, 16, 3, stride=1, padding=1), nn.ELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten(), nn.Linear(32 * 3 * 3, 128), nn.ELU(),
            )
            actor_features = 227
        self.actor = nn.Sequential(
            nn.Linear(actor_features, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(critic_obs_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((num_actions,), math.log(action_std)))

    def actor_features(self, observations):
        student = observations["student"]
        if self.mode == "depth8_only":
            state, depth = student[:, :99], student[:, 99:].reshape(-1, 8, 18, 32)
            return torch.cat((state, self.depth_encoder(depth.nan_to_num())), dim=-1)
        if self.mode == "bev_full":
            bev = student[:, 99:].reshape(-1, 2, 21, 23)
            return torch.cat((student[:, :99], self.bev_encoder(bev)), dim=-1)
        return student

    def mean(self, observations):
        raw = self.actor(self.actor_features(observations))
        if not self.equivariant_actor:
            return raw
        mirrored = self.mirror.student(observations["student"])
        other = self.actor(self.actor_features({"student": mirrored}))
        return .5 * (raw + self.mirror.actions(other))

    def value(self, observations):
        return self.critic(observations["critic"])

    def distribution(self, observations):
        mean = self.mean(observations)
        std = self.log_std.exp()
        if self.equivariant_actor:
            std = .5 * (std + std.index_select(0, self.mirror.joint_perm))
        return Normal(mean, std.expand_as(mean))

    def act(self, observations, deterministic=False):
        distribution = self.distribution(observations)
        return distribution.mean if deterministic else distribution.sample()

    @torch.no_grad()
    def act_inference(self, observations):
        return self.mean(observations)


def load_guidewalk_student(mode, checkpoint, observations, num_actions, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    policy = GuideWalkActorCritic(
        mode, observations["student"].shape[-1], observations["critic"].shape[-1], num_actions,
        equivariant_actor=saved.get("equivariant_actor", False),
    ).to(device)
    if saved.get("mode") != mode:
        raise ValueError(f"Checkpoint mode {saved.get('mode')!r} does not match {mode!r}")
    policy.load_state_dict(saved["model"], strict=True)
    return policy.eval()
