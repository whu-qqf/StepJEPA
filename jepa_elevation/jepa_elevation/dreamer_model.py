"""Hiking world-model adapter around pinned NM512 DreamerV3 Torch modules.

Imports the source categorical RSSM, unimix, balanced KL and symlog two-hot
reward distribution. No Dreamer actor/critic or online RL is implemented here.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/dreamerv3_torch_source"
COMMIT = "6ef8646d807cd10ce0c88e10a7e943211e7fc44c"


def upstream_modules():
    manifest = json.loads((UPSTREAM / "manifest.json").read_text())
    if manifest["commit"] != COMMIT:
        raise RuntimeError("Unexpected Dreamer source version")
    for name, digest in manifest["files_sha256"].items():
        if hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Modified Dreamer source: {name}")
    sys.path.insert(0, str(UPSTREAM))
    for name in ("tools", "networks"):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != UPSTREAM / f"{name}.py":
            raise RuntimeError(f"Conflicting module import: {name}")
    return importlib.import_module("networks"), importlib.import_module("tools")


class DreamerHeightModel(nn.Module):
    def __init__(self, mean=None, std=None, prior=None, action_scale=None, height_scale=.1, device="cpu"):
        super().__init__()
        networks, tools = upstream_modules()
        self.tools = tools
        self.register_buffer("state_mean", torch.zeros(99) if mean is None else mean.clone())
        self.register_buffer("state_std", torch.ones(99) if std is None else std.clone())
        self.register_buffer("prior_map", torch.zeros(21, 33) if prior is None else prior.clone())
        self.register_buffer("action_scale", torch.ones(29) if action_scale is None else action_scale.clone())
        self.register_buffer("height_scale", torch.tensor(float(height_scale)))
        self.image_encoder = nn.Sequential(nn.Conv2d(8, 32, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(), nn.Conv2d(64, 96, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(96 * 3 * 4, 128), nn.LayerNorm(128), nn.SiLU())
        self.state_encoder = nn.Sequential(nn.Linear(8 * 99, 128), nn.LayerNorm(128), nn.SiLU())
        self.rssm = networks.RSSM(stoch=32, discrete=32, deter=256, hidden=256, rec_depth=1,
                                 unimix_ratio=.01, initial="learned", num_actions=29, embed=256, device=device)
        features = 32 * 32 + 256
        self.height_decoder = nn.Sequential(nn.Linear(features, 256), nn.SiLU(), nn.Linear(256, 693))
        self.image_decoder = nn.Sequential(nn.Linear(features, 256), nn.SiLU(), nn.Linear(256, 8 * 18 * 32))
        self.state_decoder = nn.Sequential(nn.Linear(features, 256), nn.SiLU(), nn.Linear(256, 8 * 99))
        self.reward_head = networks.MLP(features, (255,), layers=2, units=256, dist="symlog_disc", outscale=0., device=device)
        self.continuation_head = networks.MLP(features, (), layers=2, units=256, dist="binary", device=device)

    def normalize_state(self, state):
        return ((state - self.state_mean) / self.state_std).clamp(-10, 10)

    def observe(self, depth, state, action, done=None):
        """action[t] is outgoing; only action[t-1] enters posterior[t]."""
        if depth.ndim != 6 or depth.shape[2:] != (8, 1, 18, 32) or state.shape != (*depth.shape[:2], 8, 99):
            raise ValueError("Expected [B,T,8,1,18,32] images and [B,T,8,99] states")
        b, t = depth.shape[:2]
        image = self.image_encoder(depth.reshape(b * t, 8, 18, 32)).reshape(b, t, 128)
        proprio = self.state_encoder(self.tools.symlog(self.normalize_state(state)).reshape(b, t, -1))
        embed = torch.cat((image, proprio), -1)
        previous_action = torch.cat((torch.zeros_like(action[:, :1]), action[:, :-1]), 1) / self.action_scale
        first = torch.ones(b, t, device=depth.device)
        if t > 1:
            first[:, 1:] = done[:, :-1].float() if done is not None else 0.
        post, priors, last = [], [], None
        for index in range(t):
            posterior, prior = self.rssm.obs_step(last, previous_action[:, index].clone(), embed[:, index],
                                                 first[:, index], sample=self.training)
            post.append(posterior)
            priors.append(prior)
            last = posterior
        post = {key: torch.stack([value[key] for value in post], 1) for key in post[0]}
        priors = {key: torch.stack([value[key] for value in priors], 1) for key in priors[0]}
        return post, priors

    def forward(self, depth, state, action, done=None):
        post, prior = self.observe(depth, state, action, done)
        features = self.rssm.get_feat(post)
        b, t = depth.shape[:2]
        # Outgoing action is used exclusively for next-state/reward predictions.
        flat_post = {key: value.flatten(0, 1) for key, value in post.items()}
        next_state = self.rssm.img_step(flat_post, (action / self.action_scale).flatten(0, 1), sample=self.training)
        next_features = self.rssm.get_feat(next_state).reshape(b, t, -1)
        return dict(height=self.height_decoder(features).reshape(b, t, 21, 33) * self.height_scale + self.prior_map,
            image=self.image_decoder(features).reshape(b, t, 8, 18, 32),
            state=self.state_decoder(features).reshape(b, t, 8, 99),
            next_image=self.image_decoder(next_features).reshape(b, t, 8, 18, 32),
            next_state=self.state_decoder(next_features).reshape(b, t, 8, 99),
            next_features=next_features, post=post, prior=prior)

    def reconstruct(self, depth, state):
        """Cold-start height prediction with exactly the baseline's eight inputs."""
        post, _ = self.observe(depth[:, None], state[:, None], depth.new_zeros(len(depth), 1, 29))
        return self.height_decoder(self.rssm.get_feat(post)[:, 0]).reshape(-1, 21, 33) * self.height_scale + self.prior_map

    def loss(self, output, batch, map_width=33):
        height_error = (output["height"] - batch["height"])[..., -map_width:][batch["valid"][..., -map_width:]]
        height_loss = (height_error / self.height_scale).square().mean()
        target_image = batch.get("clean_depth", batch["depth"]).squeeze(3)
        target_state = self.tools.symlog(self.normalize_state(batch["state"]))
        image_loss = (output["image"] - target_image).square().mean()
        state_loss = (output["state"] - target_state).square().mean()
        clean = ~batch["done"][:, :-1]
        if clean.any():
            next_image = (output["next_image"][:, :-1] - target_image[:, 1:]).square().mean((2, 3, 4))[clean].mean()
            next_state = (output["next_state"][:, :-1] - target_state[:, 1:]).square().mean((2, 3))[clean].mean()
        else:
            next_image = height_loss * 0.
            next_state = height_loss * 0.
        kl, raw_kl, dynamics, representation = self.rssm.kl_loss(output["post"], output["prior"], free=1., dyn_scale=.5, rep_scale=.1)
        reward_loss = height_loss.new_zeros(())
        if "reward" in batch:
            reward_loss = -self.reward_head(output["next_features"]).log_prob(batch["reward"][..., None]).mean()
        continuation_loss = -self.continuation_head(output["next_features"]).log_prob((~batch["terminated"])[..., None].float()).mean()
        total = height_loss + image_loss + state_loss + .5 * (next_image + next_state) + kl.mean() + reward_loss + continuation_loss
        values = dict(height_mse_m2=height_error.square().mean(), height_normalized=height_loss, image=image_loss, state=state_loss,
                      next_image=next_image, next_state=next_state, kl=raw_kl.mean(), kl_dynamics=dynamics.mean(),
                      kl_representation=representation.mean(), reward=reward_loss, continuation=continuation_loss)
        return total, {key: value.detach() for key, value in values.items()}
