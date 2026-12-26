"""Causal G1 pelvis COM velocity from LowState only. Simulation, shadow and supported-rig testing."""

import numpy as np
import torch
from torch import nn

from .g1 import DT, Q0

FORMAT = "stepjepa.pelvis_com_wys_67.v1"
WIDTH = 67
HIDDEN = 128


def features(state, acceleration):
    """Gyro, unit projected gravity, specific force, joint offsets and rates (WYS)."""
    parts = [state.angular, state.base.inv().apply([0, 0, -1]), acceleration, state.q, state.dq]
    if any(np.shape(x) != (n,) for x, n in zip(parts, (3, 3, 3, 29, 29))):
        raise ValueError("Expected pelvis IMU including accelerometer and 29 PR joints")
    x = np.concatenate(parts).astype(np.float32)
    x[9:38] -= Q0
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite velocity feature")
    return x


class VelocityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.encoder = nn.Sequential(nn.Linear(WIDTH, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU())
        self.gru = nn.GRU(96, HIDDEN, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, x, hidden=None):
        z = self.encoder(((x - self.mean) / self.scale).clamp(-8, 8))
        y, hidden = self.gru(z, hidden)
        return self.head(y), hidden


class VelocityEstimator:
    """A separate instance per stream. Discard history on reset or an input gap."""

    def __init__(self, path):
        bundle = torch.load(path, weights_only=True, map_location="cpu")
        if bundle["format"] != FORMAT or bundle["dt"] != DT:
            raise ValueError("Incompatible velocity checkpoint or sampling rate")
        self.model = VelocityNet().eval()
        self.model.load_state_dict(bundle["model"])
        if (self.model.scale <= 0).any() or not all(
            t.isfinite().all() for t in self.model.state_dict().values()
        ):
            raise ValueError("Invalid velocity weights or feature scaling")
        self.reset()

    def reset(self):
        self.hidden = None
        self.last = None

    @torch.inference_mode()
    def step(self, x, stamp):
        if (
            not np.isfinite(stamp)
            or np.shape(x) != (WIDTH,)
            or not np.isfinite(x).all()
            or (self.last is not None and stamp <= self.last)
        ):
            self.reset()
            raise ValueError("Bad velocity input or nonmonotonic timestamp")
        if self.last is not None and stamp - self.last > 1.75 * DT:
            self.reset()
        y, hidden = self.model(torch.as_tensor(x, dtype=torch.float32)[None, None], self.hidden)
        if not y.isfinite().all() or not hidden.isfinite().all():
            self.reset()
            raise ValueError("Invalid velocity estimate")
        self.last, self.hidden = stamp, hidden
        return y[0, 0].numpy().copy()
