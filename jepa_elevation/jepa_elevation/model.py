import torch
from torch import nn


class DeterministicAdaptivePool(nn.Module):
    """Adaptive average bins expressed as deterministic slice reductions.

    CUDA's native adaptive-pool backward is unavailable under strict
    determinism. These are the same floor/ceil bins, without atomic updates.
    """
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        h, w = x.shape[-2:]
        oh, ow = self.output_size
        rows = []
        for iy in range(oh):
            top, bottom = iy*h//oh, ((iy+1)*h+oh-1)//oh
            cells = []
            for ix in range(ow):
                left, right = ix*w//ow, ((ix+1)*w+ow-1)//ow
                cells.append(x[..., top:bottom, left:right].mean(dim=(-2, -1)))
            rows.append(torch.stack(cells, dim=-1))
        return torch.stack(rows, dim=-2)


class Reconstructor(nn.Module):
    """Same modules/parameters in both modes; single mode processes only t."""
    def __init__(self, state_mean, state_std, prior):
        super().__init__()
        self.register_buffer('state_mean', state_mean)
        self.register_buffer('state_std', state_std)
        self.register_buffer('prior', prior)
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            DeterministicAdaptivePool((3, 4)), nn.Flatten(), nn.Linear(48*3*4, 128), nn.SiLU())
        self.state_encoder = nn.Sequential(nn.Linear(len(state_mean), 64), nn.SiLU())
        self.memory = nn.GRU(192, 128, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 21*33))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, depth, state, mode='temporal'):
        latent = self.encode_context(depth, state, mode)
        return self.decoder(latent).reshape(len(depth), 21, 33) + self.prior

    def encode_context(self, depth, state, mode='temporal'):
        if mode == 'single':
            depth, state = depth[:, -1:], state[:, -1:]
        elif mode == 'repeat':
            depth = depth[:, -1:].expand_as(depth)
            state = state[:, -1:].expand_as(state)
        elif mode != 'temporal':
            raise ValueError(mode)
        b, t = depth.shape[:2]
        visual = self.encoder(depth.reshape(b*t, *depth.shape[2:])).reshape(b, t, -1)
        proprio = self.state_encoder(((state-self.state_mean)/self.state_std).clamp(-10, 10))
        sequence, _ = self.memory(torch.cat([visual, proprio], dim=-1))
        return sequence[:, -1]
