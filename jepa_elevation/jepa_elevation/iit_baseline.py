"""WYS input/output adapter for IIT's unmodified recurrent reconstructor."""

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/sensors2heightmap-isaaclab_source"
UPSTREAM_COMMIT = "496830427454b224619d41795559043c610c036c"
sys.path[:0] = [str(UPSTREAM / "train"), str(UPSTREAM)]
from terrain_reconstruction_mlp import build_terrain_reconstructor


def verify_upstream():
    manifest = json.loads((ROOT / "external/sensors2heightmap-isaaclab_manifest.json").read_text())
    if manifest["commit"] != UPSTREAM_COMMIT:
        raise RuntimeError("Unexpected IIT source version")
    for name in ("train/terrain_reconstruction_mlp.py", "train/provenance.py", "deploy/config.py",
                 "sensors/lidar_grid.py", "sensors/odometry.py", "robots/__init__.py"):
        if hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest() != manifest["files_sha256"][name]:
            raise RuntimeError(f"Modified IIT source: {name}")
    imported = Path(sys.modules[build_terrain_reconstructor.__module__].__file__).resolve()
    if imported != (UPSTREAM / "train/terrain_reconstruction_mlp.py").resolve():
        raise RuntimeError(f"Conflicting IIT model import: {imported}")
    return UPSTREAM_COMMIT


class DeterministicTokenPool(nn.Module):
    """Run the original pooling operator on CPU with differentiable copies.

    Torch 2.7 CUDA adaptive pooling cannot backpropagate in strict deterministic
    mode. Its CPU operator implements the same pooling windows and averages.
    Only the small encoded feature tensor crosses devices; CNN/GRU/U-Net stay
    on CUDA, and no pooling formula or source network is rewritten.
    """

    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def forward(self, features):
        return self.pool(features.cpu()).to(features.device)


class IITWYSReconstructor(nn.Module):
    """Keep the source architecture; match the existing WYS JEPA information budget.

    Input is eight normalized depth/validity frames and 99-D WYS states.
    Output is relative ground elevation [m], [B,Y=21,X=33]. State normalization
    and the fixed training-map prior are identical to the JEPA adapter. No
    native Go2 weights, 0.5 m policy offset, or hidden state across windows.
    """

    def __init__(self, mean, std, prior):
        super().__init__()
        verify_upstream()
        if mean.shape != (99,) or std.shape != mean.shape or prior.shape != (21, 33):
            raise ValueError("Expected WYS state statistics and a 21x33 prior")
        self.register_buffer("state_mean", mean.clone())
        self.register_buffer("state_std", std.clone())
        self.register_buffer("prior", prior.clone())
        self.model_config = dict(proprio_dim=99, depth_channels=2, heightmap_size=(21, 33), sensor="depth")
        self.model = build_terrain_reconstructor(self.model_config)
        self.model.depth_encoder.token_pool = DeterministicTokenPool(self.model.depth_encoder.token_pool)

    def training_outputs(self, depth, state):
        if depth.ndim != 5 or depth.shape[1:] != (8, 2, 36, 64) or state.shape != (*depth.shape[:2], 99):
            raise ValueError("Expected [B,8,2,36,64] depth and [B,8,99] states")
        normalized = ((state - self.state_mean) / self.state_std).clamp(-10, 10)
        # hidden_state=None starts each sample at zero, as in the matched JEPA window.
        output = self.model(depth_data=depth, robot_info=normalized, hidden_state=None)
        return (output.rough_heightmap[:, -1, 0] + self.prior,
                output.refined_heightmap[:, -1, 0] + self.prior)

    def forward(self, depth, state):
        return self.training_outputs(depth, state)[1]
