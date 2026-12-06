"""Height reconstruction using pinned, unmodified WMP network components."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/wmp_source"
COMMIT = "c232c115ada4517453ebded5019078ba055456de"


def upstream():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    assert manifest["commit"] == COMMIT
    for name, digest in manifest["files_sha256"].items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Changed WMP source: {name}")
    # A distinct package name prevents collisions with the other Dreamer adapter.
    return importlib.import_module("external.wmp_source.dreamer.networks")


class WMPHeight(nn.Module):
    def __init__(self, mean, std, prior, action_scale, height_scale, device="cpu", edge_head=False, rear_from_prior=False):
        super().__init__()
        self.rear_from_prior = rear_from_prior
        net = upstream()
        self.register_buffer("state_mean", mean.clone())
        self.register_buffer("state_std", std.clone())
        self.register_buffer("prior_map", prior.clone())
        self.register_buffer("action_scale", action_scale.clone())
        self.register_buffer("height_scale", torch.tensor(float(height_scale)))
        self.image_encoder = net.ConvEncoder((18, 32, 1), depth=32, act="SiLU")
        # Construct source components individually: upstream composite encoders
        # hardcode the MLP's default CUDA device, preventing portable CPU tests.
        self.state_encoder = net.MLP(99, None, layers=5, units=1024, act="SiLU",
                                     symlog_inputs=True, device=device)
        self.rssm = net.RSSM(stoch=32, deter=512, hidden=512, discrete=32,
                             unimix_ratio=.01, initial="learned", num_actions=5 * 29,
                             embed=self.image_encoder.outdim + 1024, device=device)
        features = 512 + 32 * 32
        self.image_decoder = net.ConvDecoder(features, shape=(1, 18, 32), depth=32, act="SiLU")
        self.state_decoder = net.MLP(features, (99,), layers=5, units=1024, act="SiLU",
                                    dist="symlog_mse", device=device)
        self.height_decoder = net.ConvDecoder(features, shape=(1, *prior.shape), depth=32,
                                              act="SiLU", outscale=1.)
        last = [layer for layer in self.height_decoder.layers if isinstance(layer, nn.ConvTranspose2d)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

        self.edge_decoder = (net.ConvDecoder(features, shape=(1, *prior.shape), depth=32,
                                            act="SiLU") if edge_head else None)

    def normalized_state(self, state):
        return ((state - self.state_mean) / self.state_std).clamp(-10, 10)

    def encode(self, depth, state):
        image = depth.permute(0, 1, 3, 4, 2).clone()
        return torch.cat((self.image_encoder(image), self.state_encoder(self.normalized_state(state))), -1)

    def transition(self, embed, incoming_actions, carry, reset):
        previous = None if carry is None else {key: value.clone() for key, value in carry.items()}
        return self.rssm.obs_step(previous, (incoming_actions / self.action_scale).flatten(1).clone(),
                                   embed, reset.float(), sample=self.training)

    def observe_step(self, image, state, incoming_actions, carry=None, reset=None):
        """Ingest one delayed camera frame; incoming actions end before current state."""
        if image.shape[1:] != (1, 18, 32) or state.shape[1:] != (99,) or incoming_actions.shape[1:] != (5, 29):
            raise ValueError("Expected image [B,1,18,32], state [B,99], incoming actions [B,5,29]")
        if reset is None:
            reset = image.new_full((len(image),), float(carry is None))
        # Source ConvEncoder subtracts .5 in-place; protect caller tensors and targets.
        embed = self.encode(image[:, None], state[:, None])[:, 0]
        return self.transition(embed, incoming_actions, carry, reset)

    def observe(self, depth, state, incoming_actions, reset=None):
        if depth.ndim != 5 or state.shape != (*depth.shape[:2], 99) or incoming_actions.shape != (*depth.shape[:2], 5, 29):
            raise ValueError("Expected [B,T,1,18,32], [B,T,99], [B,T,5,29]")
        embed = self.encode(depth, state)
        post, priors, carry = [], [], None
        for t in range(depth.shape[1]):
            first = depth.new_full((len(depth),), float(t == 0)) if reset is None else reset[:, t]
            carry, prior = self.transition(embed[:, t], incoming_actions[:, t], carry, first)
            post.append(carry)
            priors.append(prior)
        return ({key: torch.stack([item[key] for item in values], 1) for key in values[0]}
                for values in (post, priors))

    def height(self, features):
        return self.height_decoder(features)[..., 0] * self.height_scale + self.prior_map

    def forward(self, depth, state, incoming_actions, *, all_heights=False):
        post, prior = self.observe(depth, state, incoming_actions)
        features = self.rssm.get_feat(post)
        steps = slice(None) if all_heights else slice(-1, None)
        height = self.height(features[:, steps])
        if self.rear_from_prior:
            rear_width = self.prior_map.shape[-1] - 17
            prior_height = self.height(self.rssm.get_feat(prior)[:, steps])
            height = torch.cat((prior_height[..., :rear_width], height[..., rear_width:]), dim=-1)
        output = dict(height=height[:, -1], features=features, post=post, prior=prior)
        if all_heights:
            output["height_sequence"] = height
        return output

    def forward_skip_observation(self, depth, state, incoming_actions, skip_slots):
        """Roll out the prior after the last available observation."""
        observed = len(skip_slots) - sum(skip_slots)
        if (len(skip_slots) != depth.shape[1] or not observed
                or list(skip_slots) != [False] * observed + [True] * (len(skip_slots) - observed)):
            raise ValueError("Expected an observed prefix and a missing suffix")
        post, _ = self.observe(depth[:, :observed], state[:, :observed], incoming_actions[:, :observed])
        carry = {key: value[:, -1] for key, value in post.items()}
        for actions in incoming_actions[:, observed:].unbind(1):
            carry = self.rssm.img_step(carry, (actions / self.action_scale).flatten(1), sample=False)
        return {"height": self.height(self.rssm.get_feat(carry)[:, None])[:, 0]}

    def loss(self, output, batch, objective="world_model"):
        width = self.prior_map.shape[-1]
        if "height_sequence" in output:
            prediction, target, valid = output["height_sequence"], batch["height_sequence"], batch["valid_sequence"]
        else:
            prediction, target, valid = output["height"], batch["height"], batch["valid"]
        residual = (prediction - target[..., -width:])[valid[..., -width:]]
        height_loss = (residual / self.height_scale).square().mean()
        if objective == "height_only":
            return height_loss, dict(height_mse_m2=residual.square().mean().detach())
        if objective != "world_model":
            raise ValueError(objective)
        # Source distributions sum over pixels/channels. Divide by dimension to
        # prevent a change in camera resolution from rescaling the auxiliary task.
        image = (self.image_decoder(output["features"]) - batch["depth"].permute(0, 1, 3, 4, 2)).square().mean()
        state = -self.state_decoder(output["features"]).log_prob(self.normalized_state(batch["state"])).mean() / 99
        kl, raw, dyn, rep = self.rssm.kl_loss(output["post"], output["prior"], 1., .5, .1)
        loss = height_loss + image + state + kl.mean()
        metrics = dict(height_mse_m2=residual.square().mean(), height_normalized=height_loss,
                       image=image, state=state, kl=raw.mean(), kl_weighted=kl.mean())
        return loss, {key: value.detach() for key, value in metrics.items()}
