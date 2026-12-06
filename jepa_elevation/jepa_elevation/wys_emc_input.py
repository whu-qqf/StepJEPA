"""Online EMC and trained U-Net completion for the WYS stair demo."""
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch

from .wys_map_input import WYSReconstruction


class WYSEMCReconstruction(WYSReconstruction):
    def __init__(self, checkpoint, env):
        root = Path(__file__).resolve().parents[1]
        source = root / "external/elevation_mapping_cupy_source/elevation_mapping_cupy"
        sys.path.extend((str(source / "script"), str(root / "external/emc_runtime")))
        import cupy
        from elevation_mapping_cupy.elevation_mapping import ElevationMap
        from elevation_mapping_cupy.parameter import Parameter
        from .iit_baseline import verify_upstream
        verify_upstream()
        from terrain_reconstruction_mlp import ConditionalUNetRefiner

        self.cp = cupy
        config = source / "config/core"
        self.settings = Parameter(resolution=.05, map_length=4.05, use_chainer=False,
                                  weight_file=str(config / "weights.dat"),
                                  plugin_config_file=str(config / "plugin_config.yaml"))
        self.settings.update()
        self.mapper = ElevationMap(self.settings)
        self.model = ConditionalUNetRefiner(2, 16).to(env.device).eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        prior_checkpoint = root / "experiments/wys_six_gap/elev_jepa/best.pt"
        self.prior = torch.load(prior_checkpoint, map_location="cpu", weights_only=True)["model"]["prior_map"].to(env.device)
        y, x = np.meshgrid(np.arange(-10, 11), np.arange(-6, 17), indexing="ij")
        self.grid = np.stack((x, y, np.zeros_like(x)), axis=-1) * .05
        self.history = deque()
        self.episode = None
        self.find_scan(env)

    def reconstruct(self, record):
        from scipy.spatial.transform import Rotation
        from fpm.depth_geometry import backproject

        def rotation(key):
            quat = record[key][0].cpu().numpy()
            return Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix().astype(np.float32)

        episode = int(record["episode_id"][0])
        if episode != self.episode:
            self.mapper.clear()
            self.history.clear()
            self.episode = episode
        step = int(record["step"][0])
        if bool(record["sample_valid"][0]):
            intrinsic = record["intrinsics"].clone()
            intrinsic[:, 0, 2] -= 16
            intrinsic[:, 1, 2] -= 18
            depth = record["hiking_depth_normalized"] * 2.5
            points = backproject(depth, intrinsic)[0]
            mask = (record["depth_valid"] & record["depth_ground_hit"])[0, 18:, 16:48].flatten()
            mask &= (depth.isfinite() & (depth > 0) & (depth < 2.5))[0].flatten()
            self.history.append((step, points[mask].cpu().numpy(), rotation("camera_quat_wxyz"),
                                 record["camera_pos_w"][0].cpu().numpy(),
                                 record["map_pos_w"][0].cpu().numpy(), rotation("map_quat_wxyz")))
        endpoint = step - int(record["hiking_delay_frames"].reshape(-1)[0].ceil())
        while self.history and self.history[0][0] <= endpoint:
            _, points, camera_rot, camera_pos, map_pos, map_rot = self.history.popleft()
            if len(points):
                self.mapper.move_to(map_pos, map_rot)
                self.mapper.update_time()
                self.mapper.update_variance()
                self.mapper.input_pointcloud(points, ["x", "y", "z"], camera_rot, camera_pos, 0., 0.)
        position = record["map_pos_w"][0].cpu().numpy()
        world = self.grid @ rotation("map_quat_wxyz").T + position
        relative = world[..., :2] - self.cp.asnumpy(self.mapper.center[:2])
        ix, iy = (np.floor(relative / .05 + self.settings.cell_n / 2).astype(int) - 1).transpose(2, 0, 1)
        layer = self.cp.asnumpy(self.mapper.get_elevation())
        inside = (ix >= 0) & (ix < layer.shape[0]) & (iy >= 0) & (iy < layer.shape[1])
        sparse = np.full(ix.shape, np.nan, np.float32)
        sparse[inside] = layer[ix[inside], iy[inside]] - position[2]
        sparse = torch.from_numpy(sparse).to(self.prior.device)
        observed = sparse.isfinite()
        centered = torch.where(observed, sparse - self.prior, 0)
        correction = self.model(torch.stack((centered, observed.to(centered.dtype)))[None])[0, 0]
        return torch.where(observed, sparse, self.prior + correction)[None]
