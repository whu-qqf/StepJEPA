"""Latency-optimized StepJEPA runtime for on-board Orin inference.

The recurrent reconstructor runs on the requested device. The small BEV
projection, foothold model, patch gathering and actor run on the CPU, and the
reconstructor result crosses the device boundary once per decision. Outputs
are float32 CPU tensors so callers can convert them to NumPy without a second
device synchronization.
"""

from collections import deque
import time
from pathlib import Path

import numpy as np
import torch

from ..calibration import K_CROP


class FastStepJEPARuntime:
    """Equivalent to StepJEPARuntime with a single-GPU-sync fast path."""

    HISTORY_OFFSETS = (35, 30, 25, 20, 15, 10, 5, 0)

    def __init__(self, bundle_dir, device="cpu", *, depth_delay_frames=0):
        self.device = torch.device(device)
        if depth_delay_frames not in (0, 1):
            raise ValueError("depth_delay_frames must be 0 or 1")
        self.depth_delay_frames = depth_delay_frames
        root = Path(bundle_dir)
        self.actor = torch.jit.load(str(root / "actor.ts"), map_location="cpu").eval()
        self.foothold = torch.jit.load(str(root / "foothold_predictor.ts"), map_location="cpu").eval()
        bev_name = "bev_sru_cuda.ts" if self.device.type == "cuda" else "bev_sru.ts"
        bev_path = root / bev_name
        if not bev_path.is_file():
            raise FileNotFoundError(
                f"Missing {bev_name} for device {self.device}. Re-export the deployment bundle "
                "with a matching CPU or CUDA BEV-SRU artifact."
            )
        self.reconstructor = torch.jit.load(str(bev_path), map_location=self.device).eval()

        self._graph = None
        self._graph_height = None
        self._graph_support = None
        self._graph_coarse = None
        self._graph_state = None

        vv, uu = np.mgrid[:18, :32]
        self._u = (uu.astype(np.float32).reshape(-1) + np.float32(0.5))
        self._v = (vv.astype(np.float32).reshape(-1) + np.float32(0.5))
        offsets = np.arange(-3, 4)
        dx, dy = np.meshgrid(offsets, offsets, indexing="ij")
        self._dx = dx.reshape(-1)
        self._dy = dy.reshape(-1)
        self.reset()

    trace = None

    def reset(self, *, depth_delay_frames=None):
        if self.trace is not None:
            self.trace.reset()
        if depth_delay_frames is not None:
            if depth_delay_frames not in (0, 1):
                raise ValueError("depth_delay_frames must be 0 or 1")
            self.depth_delay_frames = depth_delay_frames
        self._depth = deque(maxlen=40)
        self._state = deque(maxlen=40)
        self._geometry = deque(maxlen=40)
        self._age = 0
        self._previous_fpm_state = None

    @staticmethod
    def _array(value, shape, name):
        if isinstance(value, torch.Tensor):
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} must be finite with shape {shape}")
            array = value.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            array = np.asarray(value, dtype=np.float32)
            if array.shape != shape:
                raise ValueError(f"{name} must be finite with shape {shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
        return np.ascontiguousarray(array, dtype=np.float32)

    def _window_indices(self):
        offsets = np.asarray(self.HISTORY_OFFSETS, dtype=np.int32)
        state_lags = np.minimum(offsets, self._age)
        depth_lags = np.minimum(offsets + self.depth_delay_frames, self._age)
        n_state, n_depth = len(self._state), len(self._depth)
        return (
            [n_state - 1 - int(x) for x in state_lags],
            [n_depth - 1 - int(x) for x in depth_lags],
        )

    def _project_batch(self, depths, intrinsics, quats, translations):
        """NumPy equivalent of StepJEPARuntime._project for all history frames."""
        n = depths.shape[0]
        d = depths.reshape(n, -1)
        z = d * np.float32(2.5)
        x = (self._u[None, :] - intrinsics[:, 0, 2, None]) / intrinsics[:, 0, 0, None] * z
        y = (self._v[None, :] - intrinsics[:, 1, 2, None]) / intrinsics[:, 1, 1, None] * z
        points = np.stack((z, -x, -y), axis=-1)
        xyz = quats[:, None, 1:]
        uv = np.cross(xyz, points)
        points = (
            points
            + np.float32(2.0) * (quats[:, None, 0:1] * uv + np.cross(xyz, uv))
            + translations[:, None, :]
        )
        valid = (d > 0.0) & (d < 1.0)
        safe = np.nan_to_num(points, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        ix = np.round(safe[:, :, 0] / np.float32(0.05) + np.float32(16.0)).astype(np.int64)
        iy = np.round(safe[:, :, 1] / np.float32(0.05) + np.float32(10.0)).astype(np.int64)
        valid &= np.isfinite(points).all(axis=-1) & (ix >= 0) & (ix < 33) & (iy >= 0) & (iy < 21)
        index = np.clip(iy * 33 + ix, 0, 692)
        grid = np.full((n, 693), -np.inf, dtype=np.float32)
        for j in range(n):
            mask = valid[j]
            if mask.any():
                np.maximum.at(grid[j], index[j, mask], safe[j, mask, 2])
        occupied = np.isfinite(grid)
        grid = np.where(
            occupied, np.clip(grid, -1.5, 0.5) + np.float32(0.5), np.float32(0.0)
        ).reshape(n, 21, 33).astype(np.float32, copy=False)
        occupied = occupied.reshape(n, 21, 33).astype(np.float32)
        return np.stack((grid[:, :, -23:], occupied[:, :, -23:]), axis=1)

    @staticmethod
    def _tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))

    @torch.inference_mode()
    def step(
        self,
        depth,
        state,
        fpm_state,
        intrinsic,
        camera_to_map_quaternion,
        camera_to_map_translation,
        body_to_map,
    ):
        if self.trace is not None:
            start_ns = time.monotonic_ns()
        depth = self._array(depth, (18, 32), "depth")
        if (depth < 0).any() or (depth > 1).any():
            raise ValueError("depth must be normalized to [0, 1]")
        state = self._array(state, (99,), "state")
        fpm_state = self._array(fpm_state, (70,), "fpm_state")
        intrinsic = self._array(intrinsic, (3, 3), "intrinsic")
        quaternion = self._array(camera_to_map_quaternion, (4,), "camera_to_map_quaternion")
        translation = self._array(camera_to_map_translation, (3,), "camera_to_map_translation")
        body_to_map = self._array(body_to_map, (2, 3), "body_to_map")

        self._depth.append(depth.copy())
        self._state.append(state.copy())
        self._geometry.append((intrinsic.copy(), quaternion.copy(), translation.copy()))
        state_indices, depth_indices = self._window_indices()
        depths = np.stack([self._depth[i] for i in depth_indices], axis=0)
        intrinsics = np.stack([self._geometry[i][0] for i in depth_indices], axis=0)
        quaternions = np.stack([self._geometry[i][1] for i in depth_indices], axis=0)
        translations = np.stack([self._geometry[i][2] for i in depth_indices], axis=0)
        states = np.stack([self._state[i] for i in state_indices], axis=0)

        coarse = self._project_batch(depths, intrinsics, quaternions, translations)
        if self._graph is not None:
            self._graph_coarse.copy_(torch.from_numpy(coarse[None]))
            self._graph_state.copy_(torch.from_numpy(states[None]))
            self._graph.replay()
            height_g, support_g = self._graph_height, self._graph_support
        else:
            coarse_t = torch.from_numpy(coarse[None]).to(self.device)
            state_t = torch.from_numpy(states[None]).to(self.device)
            height_g, support_g = self.reconstructor(coarse_t, state_t)

        fpm_input = fpm_state if self._previous_fpm_state is None else self._previous_fpm_state
        feet_body = np.asarray(
            self.foothold(torch.from_numpy(fpm_input)[None])[0].numpy(),
            dtype=np.float32,
        ).reshape(2, 2)

        height_flat = height_g[0].reshape(-1)
        support_flat = support_g[0].reshape(-1)
        n_height = height_flat.numel()
        combined = torch.cat((height_flat, support_flat)).detach().cpu().numpy()
        height = combined[:n_height].reshape(height_g[0].shape).copy()
        support = combined[n_height:].reshape(support_g[0].shape).copy()

        feet_homogeneous = np.concatenate(
            (feet_body, np.ones((2, 1), dtype=np.float32)), axis=1
        )
        feet_map = np.ascontiguousarray(feet_homogeneous @ body_to_map.T, dtype=np.float32)
        grid_coordinates = (feet_map + np.array((0.30, 0.50), dtype=np.float32)) / np.float32(0.05)
        anchor = np.round(grid_coordinates).astype(np.int64)
        x_index = anchor[:, 0, None] + self._dx[None, :]
        y_index = anchor[:, 1, None] + self._dy[None, :]
        valid = (x_index >= 0) & (x_index < 23) & (y_index >= 0) & (y_index < 21)
        gather = np.clip(y_index, 0, 20) * 23 + np.clip(x_index, 0, 22)
        height_patch = height.reshape(-1)[gather]
        support_patch = support.reshape(-1)[gather]
        height_patch = np.where(
            valid, np.clip(-height_patch - 0.5, -1.0, 1.0), 0.0
        ).astype(np.float32)
        support_patch = np.where(valid, support_patch, 0.0).astype(np.float32)
        foothold_features = np.concatenate((feet_body, height_patch), axis=1).reshape(-1)
        actor_input = np.concatenate(
            (states[-1], foothold_features, support_patch.reshape(-1))
        ).astype(np.float32)
        action = np.array(
            self.actor(torch.from_numpy(actor_input[None]))[0].numpy(),
            dtype=np.float32,
            copy=True,
        )
        if self.trace is not None:
            self.trace.model(self._age, start_ns, state, fpm_state, fpm_input, depth,
                             intrinsic, quaternion, translation, body_to_map, states, coarse,
                             height, support, feet_body, feet_map, valid, actor_input, action)
        self._previous_fpm_state = fpm_state.copy()
        self._age += 1

        return {
            "action": self._tensor(action),
            "depth": self._tensor(depths[-1].copy()),
            "coarse": self._tensor(coarse[-1].copy()),
            "height": self._tensor(height),
            "support_probability": self._tensor(support),
            "feet_body": self._tensor(feet_body),
            "feet_map": self._tensor(feet_map),
            "actor_observation": self._tensor(actor_input),
        }

    @torch.inference_mode()
    def warmup(self, steps=4):
        """Run representative CUDA kernels once, then clear temporal history."""
        steps = int(steps)
        if steps <= 0:
            return
        depth = np.full((18, 32), 0.1, dtype=np.float32)
        state = np.zeros(99, dtype=np.float32)
        fpm_state = np.zeros(70, dtype=np.float32)
        quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        translation = np.zeros(3, dtype=np.float32)
        body_to_map = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        for _ in range(steps):
            self.step(depth, state, fpm_state, K_CROP, quaternion, translation, body_to_map)
        if self.device.type == "cuda":
            self._capture_graph()
        self.reset()

    def _capture_graph(self):
        """Capture the fixed-shape reconstructor. Fall back to eager on failure."""
        if self.device.type != "cuda" or self._graph is not None:
            return
        try:
            self._graph_coarse = torch.zeros(
                (1, 8, 2, 21, 23), dtype=torch.float32, device=self.device
            )
            self._graph_state = torch.zeros((1, 8, 99), dtype=torch.float32, device=self.device)
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.reconstructor(self._graph_coarse, self._graph_state)
            torch.cuda.current_stream(self.device).wait_stream(side)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                height, support = self.reconstructor(self._graph_coarse, self._graph_state)
            torch.cuda.synchronize(self.device)
        except Exception:
            self._graph = None
            self._graph_height = None
            self._graph_support = None
            self._graph_coarse = None
            self._graph_state = None
            return
        self._graph = graph
        self._graph_height = height
        self._graph_support = support
