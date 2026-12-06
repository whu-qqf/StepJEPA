"""Single-channel Hiking adapters around pinned official JEPA and IIT modules."""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from .official_vjepa import (OfficialDepthJEPA, VisionTransformer, VisionTransformerPredictor,
                             _MaskGenerator, apply_masks, verify_upstream)
from .iit_baseline import IITWYSReconstructor, DeterministicTokenPool, build_terrain_reconstructor


class HikingBlockMasks:
    """Official masks on 4x3x4 nonempty patches in the padded 4x4x4 grid."""
    def __init__(self):
        self.generators = [_MaskGenerator(crop_size=(24, 32), num_frames=8, spatial_patch_size=8,
            temporal_patch_size=2, spatial_pred_mask_scale=(scale, scale), temporal_pred_mask_scale=(1., 1.),
            aspect_ratio=(.75, 1.5), npred=blocks) for scale, blocks in ((.15, 8), (.7, 2))]

    def __call__(self, batch_size, device):
        output = []
        for generator in self.generators:
            context, target = generator(batch_size)
            output.append(tuple(((value // 12) * 16 + value % 12).to(device) for value in (context, target)))
        return output


def hiking_distance_weights(context, target):
    def coordinates(ids):
        return torch.stack((ids // 16, (ids % 16) // 4, ids % 4), dim=-1).float()
    return torch.cdist(coordinates(context), coordinates(target)).amin(-1).sqrt().clamp(min=1e-6).reciprocal()


class HikingJEPA(OfficialDepthJEPA):
    """Official ViT/predictor, 18x32 one-channel input padded to 32x32.

    Reuses the existing WYS state GRU, teacher EMA and prediction objective.
    Only patch layout, input channels, head dimension and distance coordinates
    change. Fully padded patches are never masked targets or visible context.
    """
    def __init__(self, mean, std, prior, width=96):
        nn.Module.__init__(self)
        verify_upstream()
        self.width = width
        self.register_buffer("state_mean", mean.clone())
        self.register_buffer("state_std", std.clone())
        self.register_buffer("prior", prior.clone())
        config = dict(img_size=(32, 32), patch_size=8, num_frames=8, tubelet_size=2, embed_dim=width,
                      num_heads=4, use_rope=True, interpolate_rope=False, is_causal=False, n_output_distillation=4)
        self.encoder = VisionTransformer(**config, in_chans=1, depth=12, use_sdpa=False)
        self.predictor = VisionTransformerPredictor(**config, predictor_embed_dim=width, depth=4,
            use_mask_tokens=True, num_mask_tokens=2, return_all_tokens=True, zero_init_mask_tokens=True)
        for block in self.predictor.predictor_blocks:
            block.attn.use_sdpa = False
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.state_memory = nn.GRU(len(mean), 64, batch_first=True)
        self.state_to_context = nn.Linear(64, 4 * width, bias=False)
        nn.init.zeros_(self.state_to_context.weight)
        self.height_head = nn.Sequential(nn.Linear(12 * width + 64, 256), nn.GELU(), nn.Linear(256, 693))
        nn.init.zeros_(self.height_head[-1].weight)
        nn.init.zeros_(self.height_head[-1].bias)

    @staticmethod
    def video(depth):
        if depth.shape[1:] != (8, 1, 18, 32):
            raise ValueError("Expected [B,8,1,18,32] Hiking images")
        return F.pad(depth.permute(0, 2, 1, 3, 4), (0, 0, 0, 14))

    def forward(self, depth, state):
        features = self.encoder(self.video(depth), training=True)
        latest = features[:, -16:-4, -self.width:].flatten(1)
        return self.height_head(torch.cat((latest, self.state_features(state)), -1)).reshape(-1, 21, 33) + self.prior

    def training_outputs(self, depth, state, masks):
        height = self(depth, state)
        video = self.video(depth)
        with torch.no_grad():
            teacher = self.target_encoder(video, training=True)
            teacher = torch.cat([F.layer_norm(level, (self.width,)) for level in teacher.split(self.width, -1)], -1)
        conditioning = self.state_to_context(self.state_features(state))[:, None]
        masked_losses, context_losses = [], []
        for mask_index, (context, target) in enumerate(masks):
            visible = self.encoder(video, masks=context, training=True)
            predicted_target, predicted_context = self.predictor(visible + conditioning, context, target, mask_index=mask_index)
            masked_losses.append((predicted_target - apply_masks(teacher, [target])).abs().mean())
            weights = hiking_distance_weights(context, target).unsqueeze(-1)
            context_losses.append(((predicted_context - apply_masks(teacher, [context])).abs() * weights).mean())
        masked, contextual = torch.stack(masked_losses).mean(), torch.stack(context_losses).mean()
        return height, masked + .5 * contextual, {"masked_loss": masked.detach(), "context_loss": contextual.detach(), "teacher": teacher.detach()}


class HikingIIT(IITWYSReconstructor):
    """Unmodified author CNN/GRU/U-Net with one-channel cropped depth."""
    def __init__(self, mean, std, prior):
        nn.Module.__init__(self)
        from .iit_baseline import verify_upstream as verify_iit
        verify_iit()
        self.register_buffer("state_mean", mean.clone())
        self.register_buffer("state_std", std.clone())
        self.register_buffer("prior", prior.clone())
        self.model_config = dict(proprio_dim=len(mean), depth_channels=1, heightmap_size=(21, 33), sensor="depth")
        self.model = build_terrain_reconstructor(self.model_config)
        self.model.depth_encoder.token_pool = DeterministicTokenPool(self.model.depth_encoder.token_pool)

    def training_outputs(self, depth, state):
        if depth.shape[1:] != (8, 1, 18, 32) or state.shape != (*depth.shape[:2], len(self.state_mean)):
            raise ValueError("Expected Hiking images and matching state history")
        normalized = ((state - self.state_mean) / self.state_std).clamp(-10, 10)
        output = self.model(depth, normalized, hidden_state=None)
        scale = getattr(self, "output_scale", 1.)
        return (output.rough_heightmap[:, -1, 0] * scale + self.prior,
                output.refined_heightmap[:, -1, 0] * scale + self.prior)
