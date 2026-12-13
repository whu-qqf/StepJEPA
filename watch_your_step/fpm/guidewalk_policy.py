"""Un-gated actor with an optional eight-frame visual stem and privileged critic."""

import math

import torch
from torch import nn
from torch.distributions import Normal


class GuideWalkActorCritic(nn.Module):
    def __init__(self, mode, actor_obs_dim, critic_obs_dim, num_actions, action_std=.225):
        super().__init__()
        if mode not in ("elev_support", "elev_only", "depth8_only"):
            raise ValueError(f"Unsupported GuideWalk mode {mode!r}")
        expected = {"elev_support": 299, "elev_only": 201, "depth8_only": 99 + 8 * 18 * 32}[mode]
        if actor_obs_dim != expected:
            raise ValueError(f"{mode} expects {expected} observation values, received {actor_obs_dim}")
        self.mode = mode
        self.depth_encoder = None
        actor_features = actor_obs_dim
        if mode == "depth8_only":
            self.depth_encoder = nn.Sequential(
                nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten(), nn.Linear(32 * 5 * 8, 102), nn.ELU(),
            )
            actor_features = 201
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
        return student

    def mean(self, observations):
        return self.actor(self.actor_features(observations))

    def value(self, observations):
        return self.critic(observations["critic"])

    def distribution(self, observations):
        mean = self.mean(observations)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def act(self, observations, deterministic=False):
        distribution = self.distribution(observations)
        return distribution.mean if deterministic else distribution.sample()

    @torch.no_grad()
    def act_inference(self, observations):
        return self.mean(observations)


def load_guidewalk_student(mode, checkpoint, observations, num_actions, device):
    policy = GuideWalkActorCritic(
        mode, observations["student"].shape[-1], observations["critic"].shape[-1], num_actions
    ).to(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved.get("mode") != mode:
        raise ValueError(f"Checkpoint mode {saved.get('mode')!r} does not match {mode!r}")
    policy.load_state_dict(saved["model"], strict=True)
    return policy.eval()
