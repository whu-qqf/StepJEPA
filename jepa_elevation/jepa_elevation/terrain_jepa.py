"""Train a terrain world model from elevation maps and distill its state to vision."""
import torch
from torch import nn
from torch.nn import functional as F

from external.sadl_source.module import SIGReg
from external.sadl_source.regularizers import CanonicalCapacityMatching
from .wmp_height import upstream


class TerrainJEPA(nn.Module):
    def __init__(self, prior, scale):
        super().__init__()
        self.register_buffer("prior_map", prior)
        self.register_buffer("height_scale", torch.as_tensor(scale))
        cells = prior.numel()
        self.encoder = nn.Sequential(nn.Linear(2 * cells, 256), nn.SiLU(), nn.Linear(256, 128))
        self.projector = nn.Linear(128, 64)
        self.memory = nn.GRU(64, 128, batch_first=True)
        self.predictor = nn.Linear(128, 64)
        self.readout = nn.Linear(128, cells)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.regularizer = CanonicalCapacityMatching(
            SIGReg(num_proj=128), output_weight=.015, bridge_weight=.01,
            ridge=.001, snr=9., mode="reference_excitation_free_energy", demand_alpha=.5,
        )

    def encode(self, height, valid):
        width = self.prior_map.shape[-1]
        valid = valid[..., -width:]
        normalized = (height[..., -width:] - self.prior_map) / self.height_scale
        inputs = torch.cat((torch.where(valid, normalized, 0).flatten(-2), valid.flatten(-2)), -1)
        features = self.encoder(inputs)
        projected = self.projector(features)
        latent, _ = self.memory(projected)
        return features, projected, latent

    def height(self, latent):
        return self.readout(latent).reshape(-1, *self.prior_map.shape) * self.height_scale + self.prior_map

    def loss(self, batch):
        features, projected, latent = self.encode(batch["height_sequence"], batch["valid_sequence"])
        prediction = F.mse_loss(self.predictor(latent[:, :-1]), projected[:, 1:])
        shape = features.shape[:2]
        if getattr(self.regularizer, "_logical_batch_shape", None) != shape:
            self.regularizer._output_collapse_reference.fill_(float("nan"))
            self.regularizer._collapse_reference_valid = False
            self.regularizer._logical_batch_shape = shape
        terms = self.regularizer(features, projected.transpose(0, 1))
        readout_loss = height_loss(self.height(latent[:, -1]), batch, self.height_scale)
        total = readout_loss + .1 * prediction + terms["loss"]
        return total, dict(height=readout_loss, latent_prediction=prediction,
                           sigreg=terms["sigreg_loss"], supply=terms["rvp_loss"])


def height_loss(prediction, batch, scale):
    width = prediction.shape[-1]
    error = prediction - batch["height"][..., -width:]
    return (error[batch["valid"][..., -width:]] / scale).square().mean()


class TerrainVision(nn.Module):
    def __init__(self, teacher, mean, std):
        super().__init__()
        self.teacher = teacher.requires_grad_(False)
        self.register_buffer("state_mean", mean)
        self.register_buffer("state_std", std)
        self.encoder = upstream().ConvEncoder((18, 32, 1), depth=32, act="SiLU")
        self.proprio = nn.Sequential(nn.Linear(99, 64), nn.SiLU())
        self.memory = nn.GRU(self.encoder.outdim + 64, 128, batch_first=True)

    def encode(self, depth, state):
        visuals = self.encoder(depth.permute(0, 1, 3, 4, 2).contiguous().clone())
        proprio = self.proprio(((state - self.state_mean) / self.state_std).clamp(-10, 10))
        latent, _ = self.memory(torch.cat((visuals, proprio), -1))
        return latent

    def forward(self, depth, state, incoming_actions=None):
        return {"height": self.teacher.height(self.encode(depth, state)[:, -1])}

    def loss(self, depth, batch):
        latent = self.encode(depth, batch["state"])
        with torch.no_grad():
            _, _, target = self.teacher.encode(batch["height_sequence"], batch["valid_sequence"])
        alignment = F.mse_loss(latent, target)
        readout_loss = height_loss(self.teacher.height(latent[:, -1]), batch, self.teacher.height_scale)
        return readout_loss + alignment, dict(height=readout_loss, latent_alignment=alignment)
