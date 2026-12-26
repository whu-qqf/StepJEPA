"""Hardware-neutral inference runtime for the StepJEPA elev-support policy.

The caller supplies the camera and robot measurements in the coordinate system
documented in README.md. This module performs temporal alignment, BEV
projection, elevation/support reconstruction, foothold prediction and actor
inference. It does not communicate with robot motors.
"""

import json
from collections import deque
from pathlib import Path

import torch


class StepJEPARuntime:
    """Run one synchronized 50 Hz policy step for a single robot.

    `depth` is a normalized, filtered 18x32 image in [0, 1]. `state` follows
    the 99-value training layout. `camera_to_map_quaternion` maps the camera
    FLU frame (forward, left, up) into the current yaw-aligned map frame.
    `body_to_map` maps base-frame foot XY coordinates into that same map frame.
    """

    HISTORY_OFFSETS = (35, 30, 25, 20, 15, 10, 5, 0)

    def __init__(self, bundle_dir, device="cpu", *, depth_delay_frames=0):
        self.device = torch.device(device)
        if depth_delay_frames not in (0, 1):
            raise ValueError("depth_delay_frames must be 0 or 1")
        self.depth_delay_frames = depth_delay_frames
        root = Path(bundle_dir)
        manifest = root / "manifest.json"
        info = json.loads(manifest.read_text()) if manifest.exists() else {}
        self.bev_full = info.get("mode") == "bev_full"
        self.actor = torch.jit.load(str(root / "actor.ts"), map_location=self.device).eval()
        bev_name = "bev_sru_cuda.ts" if self.device.type == "cuda" and not self.bev_full else "bev_sru.ts"
        bev_path = root / bev_name
        if not bev_path.is_file():
            raise FileNotFoundError(
                f"Missing {bev_name} for device {self.device}. Re-export the deployment bundle "
                "with a matching CPU or CUDA BEV-SRU artifact."
            )
        self.reconstructor = torch.jit.load(str(bev_path), map_location=self.device).eval()
        if not self.bev_full:
            self.foothold = torch.jit.load(str(root / "foothold_predictor.ts"), map_location=self.device).eval()
        self.reset()

    def reset(self, *, depth_delay_frames=None):
        if depth_delay_frames is not None:
            if depth_delay_frames not in (0, 1):
                raise ValueError("depth_delay_frames must be 0 or 1")
            self.depth_delay_frames = depth_delay_frames
        self._depth = deque(maxlen=40)
        self._state = deque(maxlen=40)
        self._geometry = deque(maxlen=40)
        self._age = 0
        if not self.bev_full:
            self._previous_fpm_state = None

    def _input(self, value, shape, name):
        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
        return tensor

    @staticmethod
    def _rotate(q, points):
        xyz = q[..., 1:].expand_as(points)
        uv = torch.cross(xyz, points, dim=-1)
        return points + 2 * (q[..., :1] * uv + torch.cross(xyz, uv, dim=-1))

    def _project(self, depth, intrinsic, camera_to_map_q, camera_to_map_t):
        """Project one normalized depth frame into a 21x23 coarse BEV."""
        height, width = depth.shape
        v, u = torch.meshgrid(
            torch.arange(height, dtype=depth.dtype, device=self.device),
            torch.arange(width, dtype=depth.dtype, device=self.device),
            indexing="ij",
        )
        z = depth.reshape(-1) * 2.5
        x = (u.reshape(-1) + .5 - intrinsic[0, 2]) / intrinsic[0, 0] * z
        y = (v.reshape(-1) + .5 - intrinsic[1, 2]) / intrinsic[1, 1] * z
        points = torch.stack((z, -x, -y), dim=-1)
        points = self._rotate(camera_to_map_q, points) + camera_to_map_t

        valid = (depth.reshape(-1) > 0) & (depth.reshape(-1) < 1)
        safe = torch.nan_to_num(points, nan=0., posinf=0., neginf=0.)
        ix = torch.round(safe[:, 0] / .05 + 16).long()
        iy = torch.round(safe[:, 1] / .05 + 10).long()
        valid &= torch.isfinite(points).all(-1) & (ix >= 0) & (ix < 33) & (iy >= 0) & (iy < 21)
        index = (iy * 33 + ix).clamp(0, 692)
        values = torch.where(valid, safe[:, 2], -torch.inf)
        grid = depth.new_full((693,), -torch.inf)
        grid.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
        occupied = torch.isfinite(grid)
        grid = torch.where(occupied, (grid.clamp(-1.5, .5) + .5), 0).reshape(21, 33)
        occupied = occupied.reshape(21, 33)
        return torch.stack((grid[:, -23:], occupied[:, -23:].to(depth.dtype)), dim=0)

    def _window(self):
        offsets = torch.tensor(self.HISTORY_OFFSETS, device=self.device)
        state_lags = offsets.clamp_max(self._age)
        depth_lags = (offsets + self.depth_delay_frames).clamp_max(self._age)
        states = list(self._state)
        depths = list(self._depth)
        geometries = list(self._geometry)
        state_indices = [len(states) - 1 - int(x) for x in state_lags]
        depth_indices = [len(depths) - 1 - int(x) for x in depth_lags]
        return (
            torch.stack([states[index] for index in state_indices]),
            [depths[index] for index in depth_indices],
            [geometries[index] for index in depth_indices],
        )

    @torch.inference_mode()
    def step(self, depth, state, fpm_state=None, intrinsic=None, camera_to_map_quaternion=None,
             camera_to_map_translation=None, body_to_map=None):
        depth = self._input(depth, (18, 32), "depth")
        if (depth < 0).any() or (depth > 1).any():
            raise ValueError("depth must be normalized to [0, 1]")
        state = self._input(state, (99,), "state")
        intrinsic = self._input(intrinsic, (3, 3), "intrinsic")
        camera_to_map_quaternion = self._input(camera_to_map_quaternion, (4,), "camera_to_map_quaternion")
        camera_to_map_translation = self._input(camera_to_map_translation, (3,), "camera_to_map_translation")
        if not self.bev_full:
            fpm_state = self._input(fpm_state, (70,), "fpm_state")
            body_to_map = self._input(body_to_map, (2, 3), "body_to_map")

        self._depth.append(depth.clone())
        self._state.append(state.clone())
        self._geometry.append((intrinsic.clone(), camera_to_map_quaternion.clone(),
                               camera_to_map_translation.clone()))
        state_history, depth_history, geometry_history = self._window()
        coarse = torch.stack([
            self._project(frame, *geometry) for frame, geometry in zip(depth_history, geometry_history)
        ])[None]
        state_batch = state_history[None]
        height, support = self.reconstructor(coarse, state_batch)
        height, support = height[0], support[0]

        if self.bev_full:
            bev_map = torch.stack(((-height - .5).clamp(-1, 1), support))
            actor_input = torch.cat((state_history[-1], bev_map.flatten()))
        else:
            fpm_input = fpm_state if self._previous_fpm_state is None else self._previous_fpm_state
            feet_body = self.foothold(fpm_input[None]).reshape(2, 2)
            feet_homogeneous = torch.cat((feet_body, torch.ones_like(feet_body[:, :1])), dim=-1)
            feet_map = feet_homogeneous @ body_to_map.T
            grid_coordinates = (feet_map + feet_map.new_tensor((.30, .50))) / .05
            anchor = grid_coordinates.round().long()
            offsets = torch.arange(-3, 4, device=self.device)
            dx, dy = torch.meshgrid(offsets, offsets, indexing="ij")
            x_index = anchor[:, 0, None] + dx.reshape(1, -1)
            y_index = anchor[:, 1, None] + dy.reshape(1, -1)
            valid = (x_index >= 0) & (x_index < 23) & (y_index >= 0) & (y_index < 21)
            gather = y_index.clamp(0, 20) * 23 + x_index.clamp(0, 22)
            height_patch = height.flatten().gather(0, gather.reshape(-1)).reshape(2, 49)
            support_patch = support.flatten().gather(0, gather.reshape(-1)).reshape(2, 49)
            valid = valid.reshape(2, 49)
            height_patch = torch.where(valid, (-height_patch - .5).clamp(-1, 1), 0)
            support_patch = torch.where(valid, support_patch, 0)
            foothold_features = torch.cat((feet_body, height_patch), dim=-1).reshape(-1)
            actor_input = torch.cat((state_history[-1], foothold_features, support_patch.reshape(-1)))
        action = self.actor(actor_input[None])[0]
        if not torch.isfinite(action).all():
            raise RuntimeError("StepJEPA produced a non-finite action")
        if not self.bev_full:
            self._previous_fpm_state = fpm_state.clone()
        self._age += 1
        return {
            "action": action,
            "depth": depth_history[-1].clone(),
            "coarse": coarse[0, -1],
            "height": height,
            "support_probability": support,
            **({} if self.bev_full else {"feet_body": feet_body, "feet_map": feet_map}),
            "actor_observation": actor_input,
        }
