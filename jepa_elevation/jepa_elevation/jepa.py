"""Future visual latent prediction with an EMA teacher, training-only branch."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .model import Reconstructor


class PredictiveReconstructor(nn.Module):
    def __init__(self, mean, std, prior):
        super().__init__()
        self.reconstructor = Reconstructor(mean, std, prior)
        self.predictor = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 128))
        self.target_encoder = copy.deepcopy(self.reconstructor.encoder)
        self.target_encoder.requires_grad_(False)

    def forward(self, depth, state, mode='temporal'):
        return self.reconstructor(depth, state, mode)

    def training_outputs(self, depth, state, future_depth):
        latent = self.reconstructor.encode_context(depth, state)
        height = self.reconstructor.decoder(latent).reshape(len(depth), 21, 33) + self.reconstructor.prior
        prediction = self.predictor(latent)
        with torch.no_grad():
            target = self.target_encoder(future_depth)
        # Feature-wise normalization; monitor raw teacher variance separately.
        predictive_loss = F.mse_loss(F.layer_norm(prediction, (128,)), F.layer_norm(target, (128,)))
        return height, predictive_loss, target

    @torch.no_grad()
    def update_teacher(self, momentum=.99):
        for target, online in zip(self.target_encoder.parameters(), self.reconstructor.encoder.parameters()):
            target.mul_(momentum).add_(online, alpha=1-momentum)
