"""Convert Hiking height predictions to the WYS ground scan convention."""
import torch


def foothold_observation(height, footholds_body, footholds_scanner, *, min_x_index=0, return_clipped=False, mask_outside=False):
    """Pack two WYS foothold patches before policy observation clipping.

    Height is ground Z minus scanner Z on the Hiking yaw-aligned 21×33 grid.
    The caller transforms WYS's planned feet into that same scanner frame.
    """
    if height.ndim != 3 or height.shape[1:] not in ((21, 33), (21, 23)):
        raise ValueError("Expected height [batch, 21, 33 or 23]")
    if footholds_body.shape != (len(height), 2, 2) or footholds_scanner.shape != (len(height), 2, 2):
        raise ValueError("Expected left and right XY coordinates in both frames")
    x_offset, y_offset = torch.meshgrid(
        torch.arange(-3, 4, device=height.device), torch.arange(-3, 4, device=height.device),
        indexing="ij",
    )
    grid_xy = (footholds_scanner + height.new_tensor([.8, .5])) / .05
    anchor = grid_xy.clamp(-64, 64).round().long()
    anchor = torch.where(grid_xy.isfinite(), anchor, 0)
    x_indices = anchor[..., 0, None] + x_offset.flatten()
    width = height.shape[-1]
    first_column = 33 - width
    min_x_index = max(min_x_index, first_column)
    x = x_indices.clamp(min_x_index, 32) - first_column
    y_indices = anchor[..., 1, None] + y_offset.flatten()
    y = y_indices.clamp(0, 20)
    grid = -height.flatten(1) - .5
    patch = grid.gather(1, (y * width + x).flatten(1)).reshape(len(height), 2, 49)
    if mask_outside:
        valid = (x_indices >= min_x_index) & (x_indices <= 32) & (y_indices >= 0) & (y_indices <= 20)
        valid &= footholds_scanner.isfinite().all(-1, keepdim=True)
        patch = patch.masked_fill(~valid, float("nan"))
    observation = torch.cat((footholds_body, patch), dim=-1).flatten(1)
    if return_clipped:
        return observation, (x_indices.clamp_min(0) < min_x_index).sum(dim=(1, 2))
    return observation


class WYSReconstruction:
    """Run the training window at each WYS control step after history warm-up."""

    def __init__(self, checkpoint, env):
        from .hiking_data import OFFSETS
        from .wmp_height import WMPHeight

        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not (saved["config"].get("latent_jepa") or saved["config"].get("zero_action_block")):
            raise ValueError("This integration uses a checkpoint trained with zero action blocks")
        state = saved["model"]
        config = saved["config"]
        if config.get("latent_jepa"):
            from .sadl_height import SADLHeight

            model = SADLHeight(
                state["state_mean"], state["state_std"], state["prior_map"],
                float(state["height_scale"]), config["sadl_weight"],
                recurrent=config.get("recurrent", "gru"), align_height=config.get("align_height", False), height_encoder=config.get("height_encoder", "mlp"), unet_refine=config.get("unet_refine", False), depth_edges=config.get("depth_edges", False),
            )
        else:
            model = WMPHeight(
                state["state_mean"], state["state_std"], state["prior_map"],
                state["action_scale"], float(state["height_scale"]), device=env.device,
                rear_from_prior=config.get("rear_from_prior", False),
            )
        self.model = model.to(env.device).eval()
        self.model.load_state_dict(state)
        self.offsets = OFFSETS.tolist()
        self.states = []
        self.find_scan(env)

    def predict_height(self, depth, state):
        if not getattr(self.model, "uses_action_blocks", True):
            return self.model(depth, state)
        return self.model(depth, state, depth.new_zeros(len(depth), depth.shape[1], 5, 29))

    def find_scan(self, env):
        manager = env.observation_manager
        start = 0
        for name, shape in zip(manager.active_terms["policy"], manager.group_obs_term_dim["policy"]):
            if name == "foothold_scan":
                if shape != (102,):
                    raise ValueError(f"Unexpected foothold observation shape: {shape}")
                self.scan = slice(start, start + 102)
                break
            start += shape[0]
        else:
            raise ValueError("WYS policy has no foothold scan term")

    def replace(self, obs, record, scanner_quat, streak, cold_start=False, min_x_index=0):
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        from .data import STATE_KEYS

        if not hasattr(self, "reconstruct"):
            state = torch.cat([record[key] for key in STATE_KEYS], dim=-1)
            self.states.append(state)
            if len(self.states) > 36:
                self.states.pop(0)
        active = torch.ones_like(streak, dtype=torch.bool) if cold_start else streak >= 37
        count = int(active.sum())
        if not count:
            return obs, active, None

        native = obs["policy"][active, self.scan]
        feet = native.reshape(count, 2, 51)[..., :2].contiguous()
        feet_3d = torch.cat((feet, torch.zeros_like(feet[..., :1])), dim=-1)
        root_q = record["root_quat_wxyz"][active, None].expand(-1, 2, -1)
        scanner_q = scanner_quat[active, None].expand(-1, 2, -1)
        feet_world = record["root_pos_w"][active, None] + quat_apply(root_q, feet_3d)
        feet_scanner = quat_apply_inverse(scanner_q, feet_world - record["map_pos_w"][active, None])[..., :2]
        if not cold_start:
            ground = foothold_observation(record["height_m"][active], feet, feet_scanner).clamp(-1, 1)
            torch.testing.assert_close(ground, native, rtol=0, atol=1e-4)

        if hasattr(self, "reconstruct"):
            height = self.reconstruct(record)
        else:
            depth = record["hiking_depth_history_normalized"][active, :, None]
            if cold_start:
                offsets = streak.new_tensor(self.offsets)
                age = (record["episode_step"][active] - 1).clamp(0, len(self.states) - 1)
                env_ids = torch.arange(count, device=streak.device)[:, None]
                states = torch.stack(self.states)[len(self.states) - 1 - torch.minimum(offsets, age[:, None]), env_ids]
                first_slot = (7 - age // 5).clamp(min=0)
                slots = torch.maximum(torch.arange(8, device=streak.device), first_slot[:, None])
                depth = depth[env_ids, slots]
                current = record["hiking_depth_normalized"][active, None, None]
                delay = record["hiking_delay_frames"][active].reshape(count, -1)[:, 0]
                depth = torch.where((age < delay.ceil())[:, None, None, None, None], current, depth)
            else:
                states = torch.stack([self.states[-1 - offset][active] for offset in self.offsets], dim=1)
            height = self.predict_height(depth, states)["height"]
        if not height.isfinite().all():
            raise RuntimeError("Nonfinite reconstructed elevation")
        self.latest_height = height
        rebuilt, clipped = foothold_observation(
            height, feet, feet_scanner, min_x_index=min_x_index, return_clipped=True,
        )
        self.clipped_points = streak.new_zeros(len(streak))
        self.clipped_points[active] = clipped
        rebuilt = rebuilt.clamp(-1, 1)
        updated = obs.clone()
        updated["policy"][active, self.scan] = rebuilt
        return updated, active, (rebuilt - native).abs().mean(dim=1)
