"""Inference architecture for the trained recurrent BEV elevation model."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fpm.depth_geometry import backproject, inverse, rasterize, rotate


def spatial_block(in_channels, out_channels, *, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GroupNorm(8, out_channels), nn.GELU(),
    )


class SharedBEVSRUEncoder(nn.Module):
    def __init__(self, warp=True):
        super().__init__()
        self.warp = warp
        self.conv_rnn = False
        self.spatial = nn.Sequential(spatial_block(2, 32), spatial_block(32, 64))
        self.proprio = nn.Sequential(nn.LayerNorm(99), nn.Linear(99, 128))
        self.update = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, groups=128),
            nn.Conv2d(128, 128, 1),
        )
        self.attention = nn.Conv2d(64, 1, 1)

    @staticmethod
    def warp_hidden(hidden, previous_state, current_state, dt=0.1):
        _, _, height, width = hidden.shape
        dtype = torch.float32 if hidden.dtype in (torch.bfloat16, torch.float16) else hidden.dtype
        device = hidden.device

        def planar_twist(state):
            state = state.to(device=device, dtype=dtype)
            return state[:, :2], state[:, 5]

        previous_velocity, previous_rate = planar_twist(previous_state)
        current_velocity, current_rate = planar_twist(current_state)
        dyaw = (previous_rate + current_rate) * (0.5 * dt)
        cos_yaw, sin_yaw = dyaw.cos(), dyaw.sin()
        vx, vy = current_velocity.unbind(-1)
        current_in_previous = torch.stack((cos_yaw * vx - sin_yaw * vy,
                                           sin_yaw * vx + cos_yaw * vy), -1)
        dx, dy = ((previous_velocity + current_in_previous) * (0.5 * dt)).unbind(-1)
        x_min = -0.30
        y_min = -0.05 * (height - 1) / 2
        x = torch.arange(width, device=device, dtype=dtype) * 0.05 + x_min
        y = torch.arange(height, device=device, dtype=dtype) * 0.05 + y_min
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        cos_yaw, sin_yaw = dyaw.cos()[:, None, None], dyaw.sin()[:, None, None]
        source_x = cos_yaw * xx - sin_yaw * yy + dx[:, None, None]
        source_y = sin_yaw * xx + cos_yaw * yy + dy[:, None, None]
        grid_x = 2 * (source_x - x_min) / ((width - 1) * 0.05) - 1
        grid_y = 2 * (source_y - y_min) / ((height - 1) * 0.05) - 1
        grid = torch.stack((grid_x, grid_y), dim=-1)
        with torch.autocast(device_type=device.type, enabled=False):
            warped = F.grid_sample(hidden.to(dtype), grid, mode="bilinear",
                                   padding_mode="zeros", align_corners=True)
        return warped.to(hidden.dtype)

    def forward(self, bev, state):
        batch, steps = bev.shape[:2]
        features = self.spatial(bev.flatten(0, 1)).unflatten(0, (batch, steps))
        scale, bias = self.proprio(state).chunk(2, dim=-1)
        features = features * (1 + scale.tanh()[..., None, None]) + bias[..., None, None]
        hidden = torch.zeros_like(features[:, 0])
        history = []
        for index, feature in enumerate(features.unbind(1)):
            if index > 0:
                hidden = self.warp_hidden(hidden, state[:, index - 1], state[:, index])
            gate, proposal = self.update(torch.cat((feature, hidden), dim=1)).chunk(2, dim=1)
            weight = gate.sigmoid() * self.attention(feature).sigmoid()
            hidden = torch.lerp(hidden, proposal.tanh().to(hidden.dtype), weight.to(hidden.dtype))
            history.append(hidden)
        return torch.stack(history, dim=1)


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = spatial_block(64, 48, stride=2)
        self.down2 = spatial_block(48, 64, stride=2)
        self.middle = spatial_block(64, 64)
        self.up1 = spatial_block(112, 48)
        self.up2 = spatial_block(114, 32)
        self.head = nn.Conv2d(32, 2, 1)

    def forward(self, features, coarse):
        mid = self.down1(features)
        deep = self.middle(self.down2(mid))
        up = F.interpolate(deep, size=mid.shape[-2:], mode="bilinear", align_corners=False)
        mid = self.up1(torch.cat((mid, up), dim=1))
        up = F.interpolate(mid, size=features.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.up2(torch.cat((features, up, coarse), dim=1)))


class BEVSRU(nn.Module):
    """Loads encoder and decoder weights from the training checkpoint."""

    def __init__(self, warp=True):
        super().__init__()
        self.encoder = SharedBEVSRUEncoder(warp=warp)
        self.refiner = Refiner()

    def forward(self, bev, state, *, last_only=False):
        latent = self.encoder(bev, state)
        if last_only:
            latent, bev = latent[:, -1:], bev[:, -1:]
        result = self.refiner(latent.flatten(0, 1), bev.flatten(0, 1))
        if result.dtype in (torch.bfloat16, torch.float16):
            result = result.float()
        height, support = result.unflatten(0, latent.shape[:2]).unbind(2)
        return height.tanh() - .5, support


def load_frozen_bev(checkpoint, device="cpu"):
    model = BEVSRU(warp=True).to(device)
    weights = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict({key: value for key, value in weights.items()
                           if key in model.state_dict()}, strict=True)
    return model.eval().requires_grad_(False)


def project_bev(depth, intrinsic, camera_quaternion, map_quaternion, shift):
    """Project normalized [B,T,18,32] depth into [B,T,2,21,23] coarse BEV."""
    batch, steps = depth.shape[:2]
    depth = depth.reshape(-1, 18, 32) * 2.5
    points = backproject(depth, intrinsic.reshape(-1, 3, 3))
    local = rotate(inverse(map_quaternion.reshape(-1, 1, 4)),
                   rotate(camera_quaternion.reshape(-1, 1, 4), points))
    local = local + shift.reshape(-1, 1, 3)
    grid, valid = rasterize(local, ((depth > 0) & (depth < 2.5)).flatten(1))
    height = ((grid.clamp(-1.5, .5) + .5) * valid).masked_fill(~valid, 0)
    return torch.stack((height[..., -23:], valid[..., -23:]), dim=1).reshape(batch, steps, 2, 21, 23)
