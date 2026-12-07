"""Depth/height adapter around pinned, unmodified official V-JEPA 2.1 modules.

The implementation of the ViT, Transformer predictor, 3-D block masks and
mask gathering is imported from Meta's source, not reproduced here.
See external/upstream_manifest.json and docs/official_implementation_audit.md.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = (ROOT/'external/vjepa2_source').resolve()
UPSTREAM_COMMIT = '204698b45b3712590f06245fbfba32d3be539812'
sys.path.insert(0, str(UPSTREAM))

from app.vjepa_2_1.models.vision_transformer import VisionTransformer
from app.vjepa_2_1.models.predictor import VisionTransformerPredictor
from src.masks.multiseq_multiblock3d import _MaskGenerator
from src.masks.utils import apply_masks


def verify_upstream():
    manifest = json.loads((ROOT/'external/upstream_manifest.json').read_text())['vjepa2']
    if manifest['commit'] != UPSTREAM_COMMIT:
        raise RuntimeError('Unexpected upstream version')
    required = ['app/vjepa_2_1/models/vision_transformer.py', 'app/vjepa_2_1/models/predictor.py',
                'app/vjepa_2_1/models/utils/modules.py', 'app/vjepa_2_1/models/utils/patch_embed.py',
                'src/masks/multiseq_multiblock3d.py', 'src/masks/utils.py', 'src/utils/tensors.py', 'LICENSE']
    for relative in required:
        digest = hashlib.sha256((UPSTREAM/relative).read_bytes()).hexdigest()
        if digest != manifest['sha256'][relative]:
            raise RuntimeError(f'Official source modified: {relative}')
    for cls in [VisionTransformer, VisionTransformerPredictor]:
        module_path = Path(sys.modules[cls.__module__].__file__).resolve()
        if UPSTREAM not in module_path.parents:
            raise RuntimeError('Conflicting app/src import from another repository')
    return manifest['commit']


class DepthBlockMasks:
    """Official two-scale block masks on the nonempty 5x8 patch region.

    Depth is padded from 36x64 to 64x64 to retain upstream square-grid predictor
    positions. Map the generator's 4x5x8 indices into the 4x8x8 ViT grid.
    Fully padded rows never become masked targets or visible context tokens.
    """
    def __init__(self):
        self.generators = [_MaskGenerator(crop_size=(40, 64), num_frames=8, spatial_patch_size=8,
            temporal_patch_size=2, spatial_pred_mask_scale=(scale, scale), temporal_pred_mask_scale=(1., 1.),
            aspect_ratio=(.75, 1.5), npred=blocks) for scale, blocks in [(.15, 8), (.7, 2)]]

    @staticmethod
    def remap(indices):
        return (indices//40)*64 + indices%40

    def __call__(self, batch_size, device):
        masks = []
        for generator in self.generators:
            context, target = generator(batch_size)
            masks.append((self.remap(context).to(device), self.remap(target).to(device)))
        return masks


def context_distance_weights(context, target):
    """Vectorized equation from upstream models/utils/masks_dist.py.

    Weight = 1/sqrt(min Euclidean token distance); source uses a loop over
    context tokens. Non-overlapping masks keep distance strictly positive.
    """
    def coordinates(ids):
        return torch.stack((ids//64, (ids%64)//8, ids%8), dim=-1).float()
    distance = torch.cdist(coordinates(context), coordinates(target)).amin(-1).sqrt()
    return distance.clamp(min=1e-6).reciprocal()


class OfficialDepthJEPA(nn.Module):
    """Width-reduced V-JEPA 2.1 architecture, trained from scratch on depth.

    Retains the official encoder's 12 blocks and four supervised levels and
    the predictor's four blocks. It is NOT the released ViT-B checkpoint.
    """
    def __init__(self, mean, std, prior, width=96):
        super().__init__()
        verify_upstream()
        if width % 24:
            raise ValueError('width must be divisible by 24 for four-head 3D RoPE')
        self.width = width
        self.register_buffer('state_mean', mean)
        self.register_buffer('state_std', std)
        self.register_buffer('prior', prior)
        config = dict(img_size=(64, 64), patch_size=8, num_frames=8, tubelet_size=2,
                      embed_dim=width, num_heads=4, use_rope=True, interpolate_rope=False,
                      is_causal=False, n_output_distillation=4)
        self.encoder = VisionTransformer(**config, in_chans=2, depth=12, use_sdpa=False)
        self.predictor = VisionTransformerPredictor(**config, predictor_embed_dim=width, depth=4,
            use_mask_tokens=True, num_mask_tokens=2, return_all_tokens=True, zero_init_mask_tokens=True)
        # The upstream predictor does not expose this flag in its constructor.
        # Set its existing attention configuration without changing source.
        for block in self.predictor.predictor_blocks:
            block.attn.use_sdpa = False
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.state_memory = nn.GRU(len(mean), 64, batch_first=True)
        self.state_to_context = nn.Linear(64, 4*width, bias=False)
        nn.init.zeros_(self.state_to_context.weight)
        self.height_head = nn.Sequential(nn.Linear(40*width+64, 256), nn.GELU(), nn.Linear(256, 693))
        nn.init.zeros_(self.height_head[-1].weight)
        nn.init.zeros_(self.height_head[-1].bias)

    @staticmethod
    def video(depth):
        if depth.shape[1:] != (8, 2, 36, 64):
            raise ValueError(f'Expected [B,8,2,36,64], got {tuple(depth.shape)}')
        return F.pad(depth.permute(0, 2, 1, 3, 4), (0, 0, 0, 28))

    def state_features(self, state):
        normalized = ((state-self.state_mean)/self.state_std).clamp(-10, 10)
        return self.state_memory(normalized)[0][:, -1]

    def forward(self, depth, state):
        # All input times are <= current t; bidirectional attention within the
        # historical window does not introduce future sensor observations.
        features = self.encoder(self.video(depth), training=True)
        latest_spatial = features[:, -64:-24, -self.width:].flatten(1)
        hidden = self.state_features(state)
        return self.height_head(torch.cat((latest_spatial, hidden), -1)).reshape(-1, 21, 33)+self.prior

    def training_outputs(self, depth, state, masks):
        height = self(depth, state)
        video = self.video(depth)
        with torch.no_grad():
            teacher = self.target_encoder(video, training=True)
            teacher = torch.cat([F.layer_norm(level, (self.width,))
                                 for level in teacher.split(self.width, dim=-1)], dim=-1)
        conditioning = self.state_to_context(self.state_features(state))[:, None]
        target_losses, context_losses = [], []
        for mask_index, (context, target) in enumerate(masks):
            # Essential: mask BEFORE encoder attention. Never gather context
            # tokens from the full-token supervised forward above.
            visible = self.encoder(video, masks=context, training=True)
            predicted_target, predicted_context = self.predictor(
                visible+conditioning, context, target, mask_index=mask_index)
            target_reference = apply_masks(teacher, [target])
            context_reference = apply_masks(teacher, [context])
            # Official config: L1, normalized teacher, unnormalized predictor,
            # masked-token loss + 0.5 * distance-weighted context loss.
            target_losses.append((predicted_target-target_reference).abs().mean())
            weights = context_distance_weights(context, target).unsqueeze(-1)
            context_losses.append(((predicted_context-context_reference).abs()*weights).mean())
        target_loss = torch.stack(target_losses).mean()
        context_loss = torch.stack(context_losses).mean()
        total = target_loss+.5*context_loss
        return height, total, {'masked_loss': target_loss.detach(), 'context_loss': context_loss.detach(),
                               'teacher': teacher.detach()}

    @torch.no_grad()
    def update_teacher(self, momentum=.99925):
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            target.mul_(momentum).add_(online, alpha=1-momentum)
