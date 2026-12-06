"""Ground-truth local-map observations and the G1 terrain-conditioned actor."""
import math

import torch
from isaaclab.managers import ObservationTermCfg
from rsl_rl.modules import ActorCritic
from torch import nn


MAP_ROWS, MAP_COLUMNS = 21, 23
MAP_CELLS = MAP_ROWS * MAP_COLUMNS
MAP_FEATURES = 64
DEPTH_ROWS, DEPTH_COLUMNS = 18, 32
DEPTH_CELLS = DEPTH_ROWS * DEPTH_COLUMNS
DEPTH_FEATURES = 128


def local_height_map(env, height_noise=0.0):
    scanner = env.scene["height_scanner"].data
    hits = scanner.ray_hits_w
    height = (hits[..., 2] - scanner.pos_w[:, 2:3]).reshape(-1, MAP_ROWS, 33)
    height = height[..., -MAP_COLUMNS:].flatten(1)
    valid = torch.isfinite(height)
    if height_noise:
        levels = env.scene.terrain.terrain_levels
        # Scale a standard normal truncated at three standard deviations.
        strength = (levels.float() / 4.0).clamp(0.0, 1.0).unsqueeze(1)
        bound = math.erf(3.0 / math.sqrt(2.0))
        normal = math.sqrt(2.0) * torch.erfinv((2.0 * torch.rand_like(height) - 1.0) * bound)
        height = height + normal * (height_noise / 3.0) * strength
    return torch.where(valid, height, 0.0)


class LocalMapActorCritic(ActorCritic):
    map_features = MAP_FEATURES

    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        policy, = obs_groups["policy"]
        state = obs[policy][..., :-MAP_CELLS]
        encoded_obs = obs.copy()
        encoded_obs[policy] = torch.cat((state, state.new_zeros(len(state), self.map_features)), dim=-1)
        super().__init__(encoded_obs, obs_groups, num_actions, **kwargs)
        self.map_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, self.map_features),
            nn.ELU(),
        )

    def get_actor_obs(self, obs):
        features = super().get_actor_obs(obs)
        height = features[..., -MAP_CELLS:].reshape(-1, 1, MAP_ROWS, MAP_COLUMNS)
        return torch.cat((features[..., :-MAP_CELLS], self.map_encoder(height)), dim=-1)


def latest_depth_image(env):
    image = env.scene["depth_camera"].data.output["distance_to_image_plane_noised"]
    return image[..., 0].flatten(1)


class VisualLocalMapActorCritic(LocalMapActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        policy, = obs_groups["policy"]
        encoded_obs = obs.copy()
        state_map = obs[policy][..., DEPTH_CELLS:]
        # The parent treats everything before the map as Actor input.
        encoded_obs[policy] = torch.cat(
            (state_map.new_zeros(len(state_map), DEPTH_FEATURES), state_map), dim=-1
        )
        super().__init__(encoded_obs, obs_groups, num_actions, **kwargs)
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * 5 * 8, DEPTH_FEATURES),
            nn.ELU(),
        )

    def get_actor_obs(self, obs):
        policy, = self.obs_groups["policy"]
        state_map = obs.copy()
        state_map[policy] = obs[policy][..., DEPTH_CELLS:]
        depth = obs[policy][..., :DEPTH_CELLS].reshape(-1, 1, DEPTH_ROWS, DEPTH_COLUMNS)
        return torch.cat((self.depth_encoder(depth), super().get_actor_obs(state_map)), dim=-1)


class WideVisualLocalMapActorCritic(VisualLocalMapActorCritic):
    map_features = 128


def configure_local_map_policy(env_cfg, agent_cfg, *, height_noise=0.0, vision=False, wide_map=False):
    # Keep the original scanner grid and crop exactly as in the Elev-JEPA targets.
    env_cfg.observations.policy.foothold_scan = ObservationTermCfg(
        func=local_height_map,
        params={"height_noise": height_noise if env_cfg.observations.policy.enable_corruption else 0.0},
    )
    env_cfg.observations.critic.foothold_scan = None
    agent_cfg.policy.class_name = "fpm.local_map_policy:LocalMapActorCritic"
    # The existing augmentation assumes two foothold patches.
    agent_cfg.algorithm.symmetry_cfg = None

    if vision:
        from jepa_elevation.hiking_camera import camera_cfg

        env_cfg.scene.depth_camera = camera_cfg()
        env_cfg.observations.policy.depth_image = ObservationTermCfg(func=latest_depth_image)
        policy_class = WideVisualLocalMapActorCritic if wide_map else VisualLocalMapActorCritic
        agent_cfg.policy.class_name = f"fpm.local_map_policy:{policy_class.__name__}"
