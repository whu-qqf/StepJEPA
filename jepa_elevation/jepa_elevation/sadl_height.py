"""Causal depth JEPA with the published SADL regularizer and a height readout."""
import torch
from torch import nn
from torch.nn import functional as F

from external.sadl_source.module import SIGReg
from external.sadl_source.regularizers import CanonicalCapacityMatching
from .wmp_height import upstream


class SADLHeight(nn.Module):
    uses_action_blocks = False

    def __init__(self, mean, std, prior, height_scale, supply_weight, *, recurrent="gru", demand_weight=.01, predictive_weight=.1, align_height=False, height_encoder="mlp", unet_refine=False, depth_edges=False):
        super().__init__()
        self.register_buffer("state_mean", mean)
        self.register_buffer("state_std", std)
        self.register_buffer("prior_map", prior)
        self.register_buffer("height_scale", torch.tensor(height_scale))
        self.encoder = upstream().ConvEncoder((18, 32, 1), depth=32, act="SiLU")
        self.proprio = nn.Sequential(nn.Linear(99, 64), nn.SiLU())
        self.spatial_memory = recurrent == "convlstm"
        if self.spatial_memory:
            from external.convlstm_source.convlstm import ConvLSTM

            self.memory = ConvLSTM(192, 32, (3, 3), 1, batch_first=True, bias=True, return_all_layers=False)
            self.memory_projection = nn.Linear(32 * 3 * 4, 128)
        else:
            memory_type = {"gru": nn.GRU, "lstm": nn.LSTM}[recurrent]
            self.memory = memory_type(self.encoder.outdim + 64, 128, batch_first=True)
        self.align_height = align_height
        self.spatial_alignment = align_height and height_encoder == "cnn"
        if self.spatial_alignment:
            self.height_encoder = nn.Sequential(
                nn.Conv2d(2, 16, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            )
        elif align_height:
            self.height_encoder = nn.Sequential(
                nn.Linear(2 * prior.numel(), 256), nn.SiLU(), nn.Linear(256, 128),
            )
        feature_width = 128 if align_height else self.encoder.outdim
        if self.spatial_alignment:
            feature_width = 32
        self.projector = nn.Sequential(nn.Linear(feature_width, 64), nn.BatchNorm1d(64))
        self.predictor = nn.Sequential(nn.Linear(64 if align_height else 128, 128), nn.SiLU(), nn.Linear(128, 64))
        self.readout = nn.Linear(128, prior.numel())
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.depth_edges = depth_edges
        self.refiner = None
        if unet_refine:
            from .iit_baseline import verify_upstream
            from terrain_reconstruction_mlp import ConditionalUNetRefiner, _context_on_heightmap

            verify_upstream()
            self.refinement_context = nn.Conv2d(128, 16, 1)
            self.refiner = ConditionalUNetRefiner(20 if depth_edges else 17, 16)
            self.context_on_heightmap = _context_on_heightmap
            nn.init.zeros_(self.refiner.output_projection.weight)
            nn.init.zeros_(self.refiner.output_projection.bias)
        self.demand = SIGReg(num_proj=128)
        self.demand_weight = demand_weight
        self.predictive_weight = predictive_weight
        self.supply = CanonicalCapacityMatching(
            self.demand, output_weight=1., bridge_weight=supply_weight,
            ridge=1e-3, snr=9., mode="reference_excitation_free_energy", demand_alpha=.5,
        )
        self.supply_weight = supply_weight

    def forward(self, depth, state, *, all_heights=False, hidden=None):
        visual = self.encoder(depth.permute(0, 1, 3, 4, 2).contiguous().clone())
        proprio = self.proprio(((state - self.state_mean) / self.state_std).clamp(-10, 10))
        if self.spatial_memory:
            visual_grid = visual.reshape(*visual.shape[:2], 128, 3, 4)
            proprio_grid = proprio[..., None, None].expand(-1, -1, -1, 3, 4)
            layers, _ = self.memory(torch.cat((visual_grid, proprio_grid), dim=2))
            latent = self.memory_projection(layers[0].flatten(2))
        else:
            latent, next_hidden = self.memory(torch.cat((visual, proprio), dim=-1), hidden)
        steps = latent if all_heights else latent[:, -1:]
        height = self.readout(steps).reshape(*steps.shape[:2], *self.prior_map.shape)
        coarse = height[:, -1]
        if self.refiner is not None:
            latest = (visual if all_heights else visual[:, -1:]).reshape(-1, 128, 3, 4)
            context = self.context_on_heightmap(self.refinement_context(latest), self.prior_map.shape)
            if self.depth_edges:
                image = (depth if all_heights else depth[:, -1:]).flatten(0, 1)
                valid = torch.isfinite(image) & (image > 0) & (image < 1)
                horizontal = torch.where(
                    valid[..., 1:] & valid[..., :-1], (image[..., 1:] - image[..., :-1]).abs(), 0,
                )
                vertical = torch.where(
                    valid[..., 1:, :] & valid[..., :-1, :], (image[..., 1:, :] - image[..., :-1, :]).abs(), 0,
                )
                edges = torch.cat((F.pad(horizontal, (0, 1)), F.pad(vertical, (0, 0, 0, 1)),
                                   valid.to(image.dtype)), dim=1)
                edge_context = self.context_on_heightmap(edges, self.prior_map.shape)
                context = torch.cat((context, edge_context), dim=1)
            residual = self.refiner(torch.cat((height.flatten(0, 1)[:, None], context), dim=1)).reshape_as(height)
            height = height + residual
        height = height * self.height_scale + self.prior_map
        output = {"height": height[:, -1]}
        if self.refiner is not None:
            output["coarse_height"] = coarse * self.height_scale + self.prior_map
        if self.training and not self.align_height:
            output["latent"] = latent
        if not self.spatial_memory:
            output["hidden"] = next_hidden
        if all_heights:
            output["height_sequence"] = height
        return output

    def loss(self, output, batch, objective="world_model", *, align_all_steps=False):
        width = self.prior_map.shape[-1]
        if "height_sequence" in output:
            prediction, target, valid = output["height_sequence"], batch["height_sequence"], batch["valid_sequence"]
        else:
            prediction, target, valid = output["height"], batch["height"], batch["valid"]
        residual = (prediction - target[..., -width:])[valid[..., -width:]]
        height_loss = (residual / self.height_scale).square().mean()
        if objective == "height_only":
            return height_loss, {"height_mse_m2": residual.detach().square().mean(),
                                 "height_normalized": height_loss.detach()}
        if self.align_height:
            if align_all_steps:
                steps = prediction.shape[1]
                prediction, target, valid = (value.flatten(0, 1) for value in (prediction, target, valid))
            else:
                prediction, target, valid = output["height"], batch["height"], batch["valid"]
            prior = self.prior_map
            normalized_pred = (prediction - prior) / self.height_scale
            normalized_target = (target[..., -width:] - prior) / self.height_scale
            mask = valid[..., -width:]
            def encode_map(value):
                inputs = torch.stack((torch.where(mask, value, 0), mask), dim=1)
                if self.spatial_alignment:
                    return self.height_encoder(inputs).flatten(2).transpose(1, 2)
                return self.height_encoder(inputs.flatten(1))[:, None]

            predicted_features = encode_map(normalized_pred)
            target_features = encode_map(normalized_target)
            combined = torch.cat((predicted_features, target_features), dim=0)
            projected = self.projector(combined.flatten(0, 1)).reshape(*combined.shape[:2], -1)
            predicted_embedding, target_embedding = projected.chunk(2, dim=0)
            predictive = F.mse_loss(self.predictor(predicted_embedding), target_embedding.detach())
            # Match the baseline regularizers on the final map.
            if align_all_steps:
                target_features = target_features[steps - 1::steps]
                target_embedding = target_embedding[steps - 1::steps]
            features = target_features
            projected_time_first = target_embedding.transpose(0, 1)
        else:
            # Clean next-frame targets from the same trainable encoder. Prediction
            # uses only the recurrent prefix, including any input occlusion.
            features = self.encoder(batch["depth"].permute(0, 1, 3, 4, 2).contiguous().clone())
            projected = self.projector(features.flatten(0, 1)).reshape(*features.shape[:2], -1)
            predictive = F.mse_loss(self.predictor(output["latent"][:, :-1]), projected[:, 1:])
            projected_time_first = projected.transpose(0, 1)
        demand = self.demand(projected_time_first)
        regularization = None
        if self.supply_weight:
            batch_shape = features.shape[:2]
            if getattr(self.supply, "_logical_batch_shape", None) != batch_shape:
                self.supply._output_collapse_reference.fill_(float("nan"))
                self.supply._collapse_reference_valid = False
                self.supply._logical_batch_shape = batch_shape
            regularization = self.supply(features, projected_time_first, output_loss=demand)
        supply = regularization["rvp_loss"] if regularization is not None else demand.new_zeros(())
        weighted_supply = supply
        total = height_loss + self.predictive_weight * predictive + self.demand_weight * demand + weighted_supply
        metrics = dict(height_mse_m2=residual.square().mean(), predictive=predictive,
                       sigreg=demand, supply=weighted_supply, height_normalized=height_loss,
                       weighted_sigreg=self.demand_weight * demand, weighted_predictive=self.predictive_weight * predictive)
        return total, {key: value.detach() for key, value in metrics.items()}
