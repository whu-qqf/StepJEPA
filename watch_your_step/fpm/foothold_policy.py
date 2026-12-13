"""Sensor gating and touchdown queries for the local-map PPO policy."""
import torch
from torch import nn
from torch.nn import functional as F
from isaaclab.managers import ObservationTermCfg
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

from .local_map_policy import (
    DEPTH_CELLS, DEPTH_COLUMNS, DEPTH_ROWS, MAP_CELLS, MAP_COLUMNS, MAP_ROWS,
    VisualLocalMapActorCritic, configure_local_map_policy, latest_depth_image, local_height_map,
)

GRID_SPACING = 0.05


def sensor_outage(env):
    # Hold each outage for two seconds, including during the transition into it.
    return (torch.arange(env.num_envs, device=env.device) + env.episode_length_buf // 100) % 10


def training_depth(env):
    return latest_depth_image(env).masked_fill((sensor_outage(env) == 0)[:, None], 0)


def training_height(env, height_noise):
    return local_height_map(env, height_noise).masked_fill((sensor_outage(env) == 1)[:, None], 0)


def scanner_pose(env):
    scan = env.scene["height_scanner"].data
    w, x, y, z = scan.quat_w.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    return torch.stack((scan.pos_w[:, 0], scan.pos_w[:, 1], yaw), dim=-1)


class GatedFootholdActorCritic(VisualLocalMapActorCritic):
    # Reserve the parent's 64 map features for a gated 64-dimensional output.
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        self.visual_projection = nn.Linear(128, 64)
        self.map_projection = nn.Linear(64 + 4 + 50, 64)
        self.gate = nn.Linear(128 + 64, 2)
        self.touchdown_head = nn.Sequential(nn.Linear(99 + 64, 128), nn.ELU(), nn.Linear(128, 4))
        self.fused_projection = nn.Linear(64, 192)
        offsets = torch.arange(-2, 3, dtype=torch.float32) * GRID_SPACING
        yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
        self.register_buffer("patch_offsets", torch.stack((xx, yy), dim=-1).reshape(25, 2))
        self.register_buffer("query_center", torch.tensor([0.25, 0.0]))
        self.register_buffer("query_extent", torch.tensor([0.45, 0.4]))

    def map_inputs(self, obs):
        policy, = self.obs_groups["policy"]
        depth, state, height = obs[policy].split((DEPTH_CELLS, 99, MAP_CELLS), dim=-1)
        return depth, state, height.reshape(-1, 1, MAP_ROWS, MAP_COLUMNS)

    def touchdown_points(self, state, map_features):
        query = self.touchdown_head(torch.cat((state, map_features), dim=-1)).reshape(-1, 2, 2)
        return self.query_center + self.query_extent * query.tanh()

    def query_points(self, obs, state, terrain):
        return self.touchdown_points(state, terrain)

    def get_actor_obs(self, obs):
        depth, state, height = self.map_inputs(obs)
        depth_ok = torch.isfinite(depth).all(-1) & depth.ne(0).any(-1)
        height_ok = torch.isfinite(height).flatten(1).all(-1) & height.flatten(1).ne(0).any(-1)
        depth = torch.where(depth_ok[:, None], depth, 0)
        height = torch.where(height_ok[:, None, None, None], height, 0)
        visual = self.depth_encoder(depth.reshape(-1, 1, DEPTH_ROWS, DEPTH_COLUMNS))
        terrain = self.map_encoder(height)
        terrain = torch.where(height_ok[:, None], terrain, 0)
        points = self.query_points(obs, state, terrain)
        patch_xy = points[:, :, None, :] + self.patch_offsets
        grid = (patch_xy - self.query_center) / height.new_tensor([0.55, 0.5])
        patches = F.grid_sample(height, grid, padding_mode="border", align_corners=True)
        visual_expert = self.visual_projection(visual)
        map_expert = self.map_projection(torch.cat((terrain, points.flatten(1), patches.flatten(1)), dim=-1))
        available = torch.stack((depth_ok, height_ok), dim=-1)
        logits = self.gate(torch.cat((visual * depth_ok[:, None], terrain), dim=-1))
        weights = logits.masked_fill(~available, torch.finfo(logits.dtype).min).softmax(-1) * available
        fused = weights[:, :1] * visual_expert + weights[:, 1:] * map_expert
        fused = self.fused_projection(fused) * available.any(-1, keepdim=True)
        return torch.cat((state, fused), dim=-1)


class GatedFPMStudent(GatedFootholdActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        policy, = obs_groups["policy"]
        base_obs = obs.copy()
        base_obs[policy] = obs[policy][..., :-4]
        super().__init__(base_obs, obs_groups, num_actions, **kwargs)
        del self.touchdown_head

    def map_inputs(self, obs):
        policy, = self.obs_groups["policy"]
        depth, state, height, _ = obs[policy].split((DEPTH_CELLS, 99, MAP_CELLS, 4), dim=-1)
        return depth, state, height.reshape(-1, 1, MAP_ROWS, MAP_COLUMNS)

    def query_points(self, obs, state, terrain):
        policy, = self.obs_groups["policy"]
        return obs[policy][:, -4:].reshape(-1, 2, 2)


class WYSPatchStudent(ActorCritic):
    """Fuse a depth embedding with the original 102-dimensional WYS readout."""

    def __init__(self, obs, obs_groups, num_actions, *, full_height=False, gate_mode="softmax", visual_frames=1, student_mode="gated", modality_dropout=0.0, **kwargs):
        if gate_mode not in ("softmax", "sigmoid"):
            raise ValueError(f"Unsupported gate mode: {gate_mode!r}")
        policy, = obs_groups["policy"]
        if student_mode not in ("gated", "depth8_only", "elev_only", "dual_concat8"):
            raise ValueError(f"Unsupported student mode: {student_mode!r}")
        self.visual_cells = 0 if student_mode == "elev_only" else visual_frames * DEPTH_CELLS
        encoded = obs.copy()
        state = obs[policy][..., self.visual_cells:self.visual_cells + 99]
        encoded[policy] = torch.cat((state, state.new_zeros(*state.shape[:-1],
                                                          204 if student_mode == "dual_concat8" else 102)), dim=-1)
        super().__init__(encoded, obs_groups, num_actions, **kwargs)
        self.gate_mode = gate_mode
        self.visual_frames = visual_frames
        self.student_mode = student_mode
        self.modality_dropout = modality_dropout
        self.depth_encoder = None
        if student_mode != "elev_only":
            self.depth_encoder = nn.Sequential(
                nn.Conv2d(visual_frames, 16, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten(), nn.Linear(32 * 5 * 8, 102), nn.ELU(),
            )
        self.gate = nn.Linear(204, 2) if student_mode == "gated" else None
        self.full_height_encoder = None
        if full_height:
            self.full_height_encoder = nn.Sequential(
                nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten(), nn.Linear(32 * 6 * 6, 102),
            )
            nn.init.zeros_(self.full_height_encoder[-1].weight)
            nn.init.zeros_(self.full_height_encoder[-1].bias)

    def get_actor_obs(self, obs):
        policy, = self.obs_groups["policy"]
        if self.student_mode == "depth8_only":
            depth, state = obs[policy].split((self.visual_cells, 99), dim=-1)
            visual = self.depth_encoder(depth.nan_to_num().reshape(-1, self.visual_frames, DEPTH_ROWS, DEPTH_COLUMNS))
            return torch.cat((state, visual), dim=-1)
        sizes = (self.visual_cells, 99, 102)
        if self.full_height_encoder is not None:
            sizes += (MAP_CELLS,)
        depth, state, footholds, *maps = obs[policy].split(sizes, dim=-1)
        depth_ok = depth.isfinite().all(-1) & depth.ne(0).any(-1)
        valid = footholds.isfinite()
        coverage = valid.reshape(-1, 2, 51)[..., 2:].float().mean(dim=(1, 2))
        depth = torch.where(depth_ok[:, None], depth, 0)
        footholds = torch.where(valid, footholds, 0)
        footholds = torch.where(coverage[:, None] > 0, footholds, 0)
        if maps:
            height = maps[0].reshape(-1, MAP_ROWS, MAP_COLUMNS)
            grid_valid = height.isfinite()
            grid_coverage = grid_valid.float().mean(dim=(1, 2))
            grid_input = torch.stack((torch.where(grid_valid, height, 0), grid_valid), dim=1)
            context = self.full_height_encoder(grid_input)
            footholds = footholds + torch.where(grid_coverage[:, None] > 0, context, 0)
            coverage = torch.maximum(coverage, grid_coverage)
        if self.student_mode == "elev_only":
            return torch.cat((state, footholds), dim=-1)
        visual = self.depth_encoder(depth.reshape(-1, self.visual_frames, DEPTH_ROWS, DEPTH_COLUMNS))
        visual = torch.where(depth_ok[:, None], visual, 0)
        if self.student_mode == "dual_concat8":
            if self.training and self.modality_dropout:
                draw = torch.rand((len(visual),), device=visual.device)
                visual = visual.masked_fill((draw < self.modality_dropout)[:, None], 0)
                footholds = footholds.masked_fill(((draw >= self.modality_dropout) & (draw < 2 * self.modality_dropout))[:, None], 0)
            return torch.cat((state, visual, footholds), dim=-1)
        reliability = torch.stack((depth_ok.to(coverage.dtype), coverage), dim=-1)
        logits = self.gate(torch.cat((visual, footholds), dim=-1))
        if self.gate_mode == "sigmoid":
            weights = torch.sigmoid(logits) * reliability
        else:
            logits = logits + reliability.clamp_min(torch.finfo(logits.dtype).tiny).log()
            available = reliability > 0
            weights = logits.masked_fill(~available, torch.finfo(logits.dtype).min).softmax(-1) * available
        fused = weights[:, :1] * visual + weights[:, 1:] * footholds
        return torch.cat((state, fused), dim=-1)


class FootholdPPO(PPO):
    def compute_returns(self, obs):
        super().compute_returns(obs)
        storage = self.storage
        current = storage.observations
        next_pose = torch.cat((current["system_pose"][1:], obs["system_pose"][None]))
        next_contact = torch.cat((current["system_contact"][1:], obs["system_contact"][None])).bool()
        new_contact = next_contact & ~current["system_contact"].bool()
        feet_world = next_pose[..., 7:21].unflatten(-1, (2, 7))[..., :2]
        target = torch.zeros_like(feet_world[0])
        valid = torch.zeros_like(new_contact[0])
        labels = torch.empty_like(feet_world)
        mask = torch.empty_like(new_contact)
        for step in reversed(range(storage.num_transitions_per_env)):
            target = torch.where(new_contact[step, :, :, None], feet_world[step], target)
            valid = (valid | new_contact[step]) & ~storage.dones[step].bool()
            x, y, yaw = current["system_pose"][step, :, -3:].unbind(-1)
            dx, dy = (target - torch.stack((x, y), dim=-1)[:, None]).unbind(-1)
            c, s = yaw.cos()[:, None], yaw.sin()[:, None]
            labels[step] = torch.stack((c * dx + s * dy, -s * dx + c * dy), dim=-1)
            mask[step] = valid
        self.touchdown_labels = labels.flatten(0, 1)
        self.touchdown_valid = mask.flatten(0, 1)

    def update(self):
        metrics = super().update()
        obs = self.storage.observations.flatten(0, 1)
        # Train the query head on a subsample. PPO also trains it through the local map reads.
        indices = torch.randperm(len(obs), device=self.device)[:4096]
        _, state, height = self.policy.map_inputs(obs[indices])
        valid = self.touchdown_valid[indices] & height.flatten(1).ne(0).any(-1)[:, None]
        targets = self.touchdown_labels[indices]
        valid &= ((targets - self.policy.query_center).abs() < self.policy.query_extent).all(-1)
        with torch.no_grad():
            features = self.policy.map_encoder(height)
        points = self.policy.touchdown_points(state, features)
        loss = (F.smooth_l1_loss(points, targets, reduction="none").sum(-1) * valid).sum() / valid.sum().clamp_min(1)
        self.optimizer.zero_grad(set_to_none=True)
        (0.1 * loss).backward()
        self.optimizer.step()
        metrics["touchdown_loss"] = loss.item()
        metrics["touchdown_labels"] = valid.sum().item()
        return metrics


def configure_foothold_policy(env_cfg, agent_cfg, *, height_noise=0.0, training=False):
    configure_local_map_policy(env_cfg, agent_cfg, height_noise=height_noise, vision=True)
    agent_cfg.policy.class_name = "fpm.foothold_policy:GatedFootholdActorCritic"
    if training:
        env_cfg.observations.policy.depth_image.func = training_depth
        env_cfg.observations.policy.foothold_scan.func = training_height
        # Reuse the existing privileged pose group to carry the map frame separately.
        env_cfg.observations.system_pose.foothold_frame = ObservationTermCfg(func=scanner_pose)
        agent_cfg.algorithm.class_name = "fpm.foothold_policy:FootholdPPO"
