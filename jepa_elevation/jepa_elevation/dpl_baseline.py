"""Paper-informed DPL-style task baseline, NOT an official DPL reproduction.

Reference: DPL arXiv:2510.07152v3, IV-A and equations (4)-(6).
Local architecture choices are documented in docs/dpl_baseline.md.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalBlock(nn.Module):
    def __init__(self, in_channels, channels, condition_dim=128):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(in_channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels), nn.SiLU())
        self.film = nn.Linear(condition_dim, 2*channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, condition):
        gamma, beta = self.film(condition).chunk(2, dim=-1)
        return self.layers(x)*(1+gamma[:, :, None, None])+beta[:, :, None, None]


class ConditionalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConditionalBlock(1, 16)
        self.enc2 = ConditionalBlock(16, 32)
        self.bottleneck = ConditionalBlock(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = ConditionalBlock(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = ConditionalBlock(32, 16)
        self.output = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, rough, condition):
        # Padding to a multiple of four; crop restores the exact WYS grid.
        height, width = rough.shape[-2:]
        x = F.pad(rough[:, None], (0, (-width)%4, 0, (-height)%4))
        e1 = self.enc1(x, condition)
        e2 = self.enc2(F.max_pool2d(e1, 2), condition)
        middle = self.bottleneck(F.max_pool2d(e2, 2), condition)
        d2 = self.dec2(torch.cat((self.up2(middle), e2), dim=1), condition)
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1), condition)
        return rough+self.output(d1)[:, 0, :height, :width]


class DPLStyleReconstructor(nn.Module):
    def __init__(self, mean, std, prior, depth_shape=(2, 36, 64)):
        super().__init__()
        self.register_buffer('state_mean', mean)
        self.register_buffer('state_std', std)
        self.register_buffer('prior', prior)
        self.depth_shape = depth_shape
        channels, rows, cols = depth_shape
        self.tokens = ((rows + 7) // 8) * ((cols + 7) // 8)
        self.depth_encoder = nn.Sequential(nn.Conv2d(channels, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU())
        self.spatial_positions = nn.Parameter(torch.randn(1, self.tokens, 96)*.02)
        self.state_encoder = nn.Sequential(nn.Linear(len(mean), 96), nn.SiLU(), nn.Linear(96, 96))
        self.cross_attention = nn.MultiheadAttention(96, 4, batch_first=True, dropout=0.)
        self.fusion_norm1 = nn.LayerNorm(96)
        self.fusion_mlp = nn.Sequential(nn.Linear(96, 192), nn.GELU(), nn.Linear(192, 96))
        self.fusion_norm2 = nn.LayerNorm(96)
        self.memory = nn.GRU(96, 128, batch_first=True)
        self.rough_decoder = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, prior.numel()))
        nn.init.zeros_(self.rough_decoder[-1].weight)
        nn.init.zeros_(self.rough_decoder[-1].bias)
        self.depth_condition = nn.Sequential(nn.Linear(self.tokens * 96, 128), nn.SiLU())
        self.refiner = ConditionalUNet()

    def components(self, depth, state, mode='normal'):
        if depth.shape[1:] != (8, *self.depth_shape) or state.shape[:2] != depth.shape[:2]:
            raise ValueError('Expected matching eight-frame depth and state histories')
        if mode == 'repeat':
            depth, state = depth[:, -1:].expand_as(depth), state[:, -1:].expand_as(state)
        elif mode != 'normal':
            raise ValueError(mode)
        batch, time = depth.shape[:2]
        visual = self.depth_encoder(depth.reshape(batch*time, *self.depth_shape)).flatten(2).transpose(1, 2)
        visual = visual+self.spatial_positions
        query = self.state_encoder(((state-self.state_mean)/self.state_std).clamp(-10, 10))
        query = query.reshape(batch*time, 1, 96)
        # Proprioception is Q, spatial visual tokens are K/V (paper Eq.4).
        # Explicit attention path avoids nondeterministic SDPA backends.
        attended, _ = self.cross_attention(query, visual, visual, need_weights=True)
        fused = self.fusion_norm1(query+attended)
        fused = self.fusion_norm2(fused+self.fusion_mlp(fused)).reshape(batch, time, 96)
        memory = self.memory(fused)[0][:, -1]
        rough = self.rough_decoder(memory).reshape(batch, *self.prior.shape)+self.prior
        latest_visual = visual.reshape(batch, time, self.tokens, 96)[:, -1]
        condition = self.depth_condition(latest_visual.flatten(1))
        return rough, condition

    def forward(self, depth, state, mode='normal'):
        rough, condition = self.components(depth, state, mode)
        return self.refiner(rough, condition)

    def training_outputs(self, depth, state):
        rough, condition = self.components(depth, state)
        return rough, self.refiner(rough, condition)

    @staticmethod
    def supervised_loss(rough, refined, target, valid):
        if not valid.any():
            raise ValueError('No valid supervision cells')
        rough_mse = (rough-target)[valid].square().mean()
        refined_l1 = (refined-target)[valid].abs().mean()
        return rough_mse+refined_l1, rough_mse, refined_l1


class HikingDPL(DPLStyleReconstructor):
    """Use the same delayed Hiking inputs as the JEPA comparison."""

    def __init__(self, mean, std, prior):
        super().__init__(mean, std, prior, depth_shape=(1, 18, 32))

    @property
    def prior_map(self):
        return self.prior

    def forward(self, depth, state, incoming_actions):
        rough, refined = self.training_outputs(depth, state)
        return {"height": refined, "rough": rough}

    def loss(self, output, batch, objective):
        width = self.prior.shape[-1]
        total, mse, l1 = self.supervised_loss(
            output["rough"], output["height"], batch["height"][..., -width:],
            batch["valid"][..., -width:],
        )
        return total, {"rough_mse": mse.detach(), "refined_l1": l1.detach()}
