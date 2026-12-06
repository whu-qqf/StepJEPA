"""Single-frame 10 Hz elevation RSSM using the pinned Dreamer dynamics."""
import torch
from torch import nn

from .dreamer_model import upstream_modules


class CAPHeightModel(nn.Module):
    def __init__(self, mean, std, prior, device):
        super().__init__()
        networks, self.tools = upstream_modules()
        self.register_buffer("state_mean", mean)
        self.register_buffer("state_std", std)
        self.register_buffer("prior_map", prior)
        self.image_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(96 * 3 * 4, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.state_encoder = nn.Sequential(nn.Linear(99, 128), nn.LayerNorm(128), nn.SiLU())
        self.rssm = networks.RSSM(stoch=32, discrete=32, deter=512, hidden=256, rec_depth=1,
                                 unimix_ratio=.01, initial="learned", num_actions=145,
                                 embed=256, device=device)
        self.height_decoder = nn.Sequential(nn.Linear(1536, 256), nn.SiLU(), nn.Linear(256, 483))
        self.image_decoder = nn.Sequential(nn.Linear(1536, 256), nn.SiLU(), nn.Linear(256, 576))
        self.state_decoder = nn.Sequential(nn.Linear(1536, 256), nn.SiLU(), nn.Linear(256, 99))

    def normalize_state(self, state):
        return self.tools.symlog(((state - self.state_mean) / self.state_std).clamp(-10, 10))

    def forward(self, depth, state, actions):
        batch, steps = depth.shape[:2]
        image = self.image_encoder(depth.flatten(0, 1)).reshape(batch, steps, 128)
        embed = torch.cat((image, self.state_encoder(self.normalize_state(state))), dim=-1)
        posterior, posts, priors = None, [], []
        first = depth.new_ones(batch)
        for step in range(steps):
            posterior, prior = self.rssm.obs_step(
                posterior, actions[:, step], embed[:, step], first, sample=self.training
            )
            first = torch.zeros_like(first)
            posts.append(posterior)
            priors.append(prior)
        post, prior = ({key: torch.stack([item[key] for item in states], dim=1)
                        for key in states[0]} for states in (posts, priors))
        feature = self.rssm.get_feat(post)
        height = self.height_decoder(feature).reshape(batch, steps, 21, 23) * .1 + self.prior_map
        return height, feature, post, prior

    def loss(self, output, batch, clean_depth):
        height, feature, post, prior = output
        error = (height - batch["height"])[batch["valid"]] / .1
        kl, _, _, _ = self.rssm.kl_loss(post, prior, free=1., dyn_scale=.5, rep_scale=.1)
        return (error.square().mean() + kl.mean()
                + (self.image_decoder(feature) - clean_depth.flatten(2)).square().mean()
                + (self.state_decoder(feature) - self.normalize_state(batch["state"])).square().mean())
