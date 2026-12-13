"""WYS PPO observations with online elevation reconstruction."""
import os
import torch
import sys
from pathlib import Path
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from fpm.depth_geometry import inverse, rotate, yaw_quaternion
from fpm.vecenv import FiniteRslRlVecEnvWrapper
from jepa_elevation.hiking_camera import delayed_observation
from jepa_elevation.hiking_data import OFFSETS
from jepa_elevation.wys_map_input import WYSReconstruction, foothold_observation


class ElevPolicyEnv(FiniteRslRlVecEnvWrapper):
    def __init__(self, env, checkpoint=None, vision=False, *, distillation=False, gated_fpm=False,
                 wys_patches=False, full_height=False, visual_frames=1, student_mode="gated",
                 bev_checkpoint=None, closed_loop_mode=None, **kwargs):
        self.cached = None
        self.distillation = distillation
        self.gated_fpm = gated_fpm
        self.wys_patches = wys_patches
        self.full_height = full_height
        self.visual_frames = visual_frames
        self.student_mode = student_mode
        self.bev_checkpoint = bev_checkpoint
        self.closed_loop_mode = closed_loop_mode
        self.evaluation_occlusion = None
        self.fixed_episode_occlusion = False
        self.evaluation_height_outage = False
        self.evaluation_depth_outage = False
        self.evaluation_reference_height = False
        super().__init__(env, **kwargs)
        self.reconstruction = None
        if checkpoint is not None:
            self.reconstruction = WYSReconstruction(checkpoint, self.unwrapped)
            self.reconstruction.model.requires_grad_(False)
        self.depth_term, self.depth_params = delayed_observation(self.unwrapped)
        self.vision = vision
        self.age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.offsets = self.age.new_tensor(self.reconstruction.offsets if self.reconstruction is not None else OFFSETS.tolist())
        self.states = []
        self.closed_loop_depth = []
        self.closed_loop_geometry = []
        self.closed_loop_coarse = []
        self.bev_verify_fp32 = os.environ.get("WYS_BEV_VERIFY_FP32") == "1"
        self.bev_bf16 = os.environ.get("WYS_BEV_BF16") == "1"
        self.closed_loop_episode_start = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.closed_loop_steps = 0
        self.alignment_diagnostics = None
        self.alignment_debug = None
        self.closed_loop_strip = torch.zeros((self.num_envs, 18, 32), device=self.device, dtype=torch.bool)
        self.closed_loop_strip_enabled = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        if closed_loop_mode is not None:
            if closed_loop_mode not in ("elev_support", "elev_only", "depth8_only"):
                raise ValueError(f"Unknown closed-loop mode: {closed_loop_mode}")
            if closed_loop_mode != "depth8_only" and bev_checkpoint is None:
                raise ValueError("BEV-SRU checkpoint is required for elevation students")
            if closed_loop_mode != "depth8_only":
                repo_root = Path(__file__).resolve().parents[2] / "jepa_elevation"
                if str(repo_root) not in sys.path:
                    sys.path.insert(0, str(repo_root))
                configured_source = os.environ.get("STEPJEPA_BEV_SOURCE")
                supplement_root = (Path(configured_source).expanduser().resolve() if configured_source
                                   else Path(bev_checkpoint).expanduser().resolve().parents[1])
                if not (supplement_root / "model.py").is_file() or not (supplement_root / "data.py").is_file():
                    raise FileNotFoundError(
                        "BEV-SRU source files model.py and data.py were not found. Set STEPJEPA_BEV_SOURCE "
                        "to their directory or place them beside the checkpoint's parent directory."
                    )
                if str(supplement_root) not in sys.path:
                    sys.path.insert(0, str(supplement_root))
                from model import Model as BEVSRUModel

                checkpoint = torch.load(bev_checkpoint, map_location="cpu", weights_only=True)
                self.bev_model = BEVSRUModel(
                    True, warp=True, alignment_weight=.01, sigreg_weight=.0005,
                    unbounded_sigreg=True,
                ).to(self.device)
                self.bev_model.load_state_dict(checkpoint, strict=True)
                self.bev_model.eval().requires_grad_(False)
                self.bev_model.encoder.eval().requires_grad_(False)
                self._bev_project = __import__("data", fromlist=["project"]).project
                self._bev_model_verified = False
            self._find_closed_loop_scan()
        self.height_targets = None
        self.strip_rng = None
        if student_mode != "gated" or closed_loop_mode is not None:
            seed = self.unwrapped.cfg.seed
            self.strip_rng = torch.Generator(device=self.device).manual_seed(
                torch.initial_seed() if seed is None else seed
            )
        if gated_fpm:
            self.strip = torch.zeros((self.num_envs, 18, 32), device=self.device, dtype=torch.bool)

    def _find_closed_loop_scan(self):
        manager = self.unwrapped.observation_manager
        start = 0
        for name, shape in zip(manager.active_terms["policy"], manager.group_obs_term_dim["policy"]):
            if name == "foothold_scan":
                if shape != (102,):
                    raise ValueError(f"Unexpected WYS foothold observation shape: {shape}")
                self.closed_loop_scan = slice(start, start + 102)
                return
            start += shape[0]
        raise ValueError("Policy observation has no WYS foothold query")

    @torch.no_grad()
    def observe(self, obs, reset):
        env = self.unwrapped
        if self.closed_loop_mode is not None:
            return self._observe_closed_loop(obs, reset)
        self.age[reset] = 0
        self.depth_term.reset(reset.nonzero().flatten())
        camera = env.scene["depth_camera"]
        camera._is_outdated[:] = True
        depth = self.depth_term(env, **self.depth_params)
        robot = env.scene["robot"].data
        state = torch.cat((robot.root_lin_vel_b, robot.root_ang_vel_b, robot.projected_gravity_b,
                           robot.joint_pos, robot.joint_vel, env.action_manager.action,
                           env.command_manager.get_command("base_velocity")), dim=-1)
        self.states.append(state)
        self.states = self.states[-36:]
        ids = torch.arange(self.num_envs, device=self.device)[:, None]
        age = self.age.clamp_max(len(self.states) - 1)
        state = torch.stack(self.states)[len(self.states) - 1 - torch.minimum(self.offsets, age[:, None]), ids]
        delay = self.depth_term._num_delayed_frames.ceil().long().reshape(-1)
        first = (7 - ((age - delay).clamp_min(0) // 5)).clamp_min(0)
        depth = depth[ids, torch.maximum(torch.arange(8, device=self.device), first[:, None])]
        current = camera.data.output["distance_to_image_plane_noised"][..., 0]
        depth = torch.where((age < delay)[:, None, None, None], current[:, None], depth)
        if self.gated_fpm:
            from jepa_elevation.wmp_data import mask_random_half

            resample = reset | (self.age % 100 == 0)
            strips = mask_random_half(torch.ones_like(self.strip)[:, None, None], generator=self.strip_rng)[:, 0, 0]
            masked = torch.rand(self.num_envs, device=self.device, generator=self.strip_rng) < 0.5
            if self.fixed_episode_occlusion or self.evaluation_occlusion is not None:
                resample = reset
            if self.evaluation_occlusion is not None:
                masked.fill_(self.evaluation_occlusion == 50)
            self.strip[resample] = (~strips & masked[:, None, None])[resample]
            depth = depth.masked_fill(self.strip[:, None], 0)
        depth_filter = getattr(self, "evaluation_depth_filter", None)
        if depth_filter is not None:
            depth = depth_filter(depth, self.age)
        if self.student_mode == "depth8_only":
            self.cached = obs.clone()
            self.cached["student"] = torch.cat((depth.flatten(1), state[:, -1]), dim=-1)
            return self.cached
        if self.height_targets is not None:
            scanner = env.scene["height_scanner"].data
            target = (scanner.ray_hits_w[..., 2] - scanner.pos_w[:, 2:3]).reshape(-1, 21, 33)[..., -23:].contiguous()
            self.height_targets.append(target)
            del self.height_targets[:-36]
            if len(self.height_targets) == len(self.states):
                times = len(self.states) - 1 - torch.minimum(self.offsets, age[:, None])
                targets = torch.stack(self.height_targets)[times, ids]
                self.reconstruction_sample = (depth[:, :, None], state, targets, self.age >= self.offsets.max() + delay)
        model = self.reconstruction.model
        if self.evaluation_reference_height:
            scanner = env.scene["height_scanner"].data
            height = (scanner.ray_hits_w[..., 2] - scanner.pos_w[:, 2:3]).reshape(-1, 21, 33)[..., -23:]
        else:
            height = self.reconstruction.predict_height(depth[:, :, None], state)["height"]
        obs = obs.clone()
        if self.distillation and not self.gated_fpm:
            obs["student"] = torch.cat((depth[:, -1].flatten(1), state[:, -1], height.flatten(1)), dim=-1)
            self.cached = obs
            return obs
        scan = self.reconstruction.scan
        feet = obs["policy"][:, scan].reshape(-1, 2, 51)[..., :2]
        feet_xyz = torch.cat((feet, torch.zeros_like(feet[..., :1])), dim=-1)
        scanner = env.scene["height_scanner"].data
        world = robot.root_pos_w[:, None] + quat_apply(robot.root_quat_w[:, None].expand(-1, 2, -1), feet_xyz)
        orientation = yaw_quaternion(scanner.quat_w) if self.wys_patches else scanner.quat_w
        local = quat_apply_inverse(orientation[:, None].expand(-1, 2, -1), world - scanner.pos_w[:, None])
        if self.gated_fpm:
            outage = (torch.arange(self.num_envs, device=self.device) + self.age // 100) % 10
            if self.student_mode != "gated" or self.fixed_episode_occlusion or self.evaluation_occlusion is not None:
                outage.fill_(-1)
            visual = depth[:, -self.visual_frames:].flatten(1).masked_fill(((outage == 0) | self.evaluation_depth_outage)[:, None], 0)
            if self.wys_patches:
                patches = foothold_observation(height, feet, local[..., :2], mask_outside=True)
                patches = torch.where(patches.isfinite(), patches.clamp(-1, 1), float("nan"))
                height_unavailable = (outage == 1) | self.evaluation_height_outage
                patches = patches.masked_fill(height_unavailable[:, None], float("nan"))
                if getattr(self, "record_evaluation_geometry", False):
                    self.evaluation_geometry = (height, feet, local[..., :2])
                inputs = (state[:, -1], patches)
                if self.student_mode != "elev_only":
                    inputs = (visual, *inputs)
                if self.full_height:
                    grid = height.flatten(1).masked_fill(height_unavailable[:, None], float("nan"))
                    inputs += (grid,)
                obs["student"] = torch.cat(inputs, dim=-1)
                self.cached = obs
                return obs
            elevation = height.flatten(1).masked_fill((outage == 1)[:, None], 0)
            obs["student"] = torch.cat((visual, state[:, -1], elevation, local[..., :2].flatten(1)), dim=-1)
            self.cached = obs
            return obs
        obs["policy"][:, scan] = foothold_observation(height, feet, local[..., :2]).clamp(-1, 1)
        if self.vision:
            obs["depth_features"] = model.encoder(depth[:, -1:, :, :, None].contiguous().clone())[:, 0]
        self.cached = obs
        return obs

    @torch.no_grad()
    def _observe_closed_loop(self, obs, reset):
        from jepa_elevation.wmp_data import mask_random_half

        env = self.unwrapped
        reset = reset.bool()
        self.age[reset] = 0
        self.depth_term.reset(reset.nonzero().flatten())
        camera = env.scene["depth_camera"]
        scanner = env.scene["height_scanner"]
        camera._is_outdated[:] = True
        scanner._is_outdated[:] = True
        depth_image = camera.data.output["distance_to_image_plane_noised"][..., 0]
        robot = env.scene["robot"].data
        state = torch.cat((robot.root_lin_vel_b, robot.root_ang_vel_b, robot.projected_gravity_b,
                           robot.joint_pos, robot.joint_vel, env.action_manager.action,
                           env.command_manager.get_command("base_velocity")), dim=-1)

        if self.closed_loop_steps == 0:
            self.closed_loop_episode_start.zero_()
        next_index = self.closed_loop_steps
        self.closed_loop_depth.append(depth_image.clone())
        self.states.append(state.clone())
        if len(self.closed_loop_depth) > 40:
            self.closed_loop_depth.pop(0)
            self.states.pop(0)
            self.closed_loop_episode_start.sub_(1).clamp_min_(0)

        if reset.any():
            # The reset observation is the first frame of a new episode. A
            # history window is padded from this frame until enough new data arrives.
            self.closed_loop_episode_start[reset] = next_index
            if self.evaluation_occlusion is None:
                from jepa_elevation.wmp_data import mask_random_half as draw_strip
                zeros = torch.zeros((int(reset.sum()), 1, 1, 18, 32), device=self.device)
                ones = torch.ones_like(zeros)
                sampled = (draw_strip(ones, generator=self.strip_rng) == 0)[:, 0, 0]
                use_strip = torch.rand(int(reset.sum()), device=self.device, generator=self.strip_rng) < .5
            else:
                from jepa_elevation.wmp_data import mask_random_half as draw_strip
                zeros = torch.zeros((int(reset.sum()), 1, 1, 18, 32), device=self.device)
                ones = torch.ones_like(zeros)
                sampled = (draw_strip(ones, generator=self.strip_rng) == 0)[:, 0, 0]
                use_strip = torch.full((int(reset.sum()),), self.evaluation_occlusion == 50,
                                       device=self.device, dtype=torch.bool)
            self.closed_loop_strip[reset] = sampled
            self.closed_loop_strip_enabled[reset] = use_strip

        delay = self.depth_term._num_delayed_frames.ceil().long().reshape(-1)
        offsets = self.offsets
        state_lag = offsets[None].expand(self.num_envs, -1).minimum(self.age[:, None])
        depth_lag = (offsets[None] + delay[:, None]).minimum(self.age[:, None])
        buffer_start = next_index - len(self.closed_loop_depth) + 1
        state_indices = (next_index - state_lag - buffer_start).clamp(0, len(self.states) - 1)
        depth_indices = (next_index - depth_lag - buffer_start).clamp(0, len(self.closed_loop_depth) - 1)
        env_ids = torch.arange(self.num_envs, device=self.device)[:, None]
        state_history = torch.stack(self.states)[state_indices, env_ids]
        strip = self.closed_loop_strip & self.closed_loop_strip_enabled[:, None, None]

        if self.closed_loop_mode == "depth8_only":
            depth_history = torch.stack(self.closed_loop_depth)[depth_indices, env_ids]
            depth_history = depth_history.masked_fill(strip[:, None], 0)
            student = torch.cat((state_history[:, -1], depth_history.flatten(1)), dim=-1)
            obs = obs.clone()
            obs["student"] = student
            self.cached = obs
            self.closed_loop_steps += 1
            return obs

        intrinsic = camera.data.intrinsic_matrices.clone()
        intrinsic[..., 0, 2] -= 16
        intrinsic[..., 1, 2] -= 18
        camera_q = camera.data.quat_w_world
        map_q = yaw_quaternion(scanner.data.quat_w)
        shift = rotate(inverse(map_q), camera.data.pos_w - scanner.data.pos_w)
        geometry_now = (intrinsic, camera_q, map_q, shift)
        current_depth = depth_image.masked_fill(strip, 0)
        current_coarse = self._bev_project(current_depth[:, None], *(x[:, None] for x in geometry_now))
        self.closed_loop_coarse.append(current_coarse[:, 0])
        if len(self.closed_loop_coarse) > 40:
            self.closed_loop_coarse.pop(0)
        coarse = torch.stack(self.closed_loop_coarse)[depth_indices, env_ids]
        if not self._bev_model_verified or self.bev_verify_fp32:
            self.closed_loop_geometry.append(tuple(x.clone() for x in geometry_now))
            if len(self.closed_loop_geometry) > 40:
                self.closed_loop_geometry.pop(0)

        batch_size = 256 if self.evaluation_occlusion is not None else 512
        heights, supports = [], []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bev_bf16):
            for bev, proprio in zip(coarse.split(batch_size), state_history.split(batch_size)):
                height_sequence, support_logits = self.bev_model(bev, proprio, last_only=True)
                heights.append(height_sequence[:, -1].float().clamp(-1.5, .5))
                supports.append(support_logits[:, -1].float().sigmoid())
        height = torch.cat(heights)
        support_prob = torch.cat(supports)

        check_alignment = not self._bev_model_verified and bool((self.age >= 35).any())
        if self.bev_verify_fp32 and check_alignment:
            depth_history = torch.stack(self.closed_loop_depth)[depth_indices, env_ids].masked_fill(strip[:, None], 0)
            geometry = tuple(torch.stack(values)[depth_indices, env_ids]
                             for values in zip(*self.closed_loop_geometry))
            reference = self._bev_project(depth_history, *geometry)
            torch.testing.assert_close(coarse, reference, rtol=0, atol=1e-5)
            with torch.autocast("cuda", enabled=False):
                outputs = [self.bev_model(bev, state)
                           for bev, state in zip(reference.split(128), state_history.split(128))]
            reference_height = torch.cat([value[:, -1] for value, _ in outputs]).clamp(-1.5, .5)
            reference_support = torch.cat([value[:, -1] for _, value in outputs]).sigmoid()
            print("[BEV parity] bf16=%s height_max_abs=%.8g support_max_abs=%.8g coarse_max_abs=%.8g" % (
                self.bev_bf16, (height - reference_height).abs().max().item(),
                (support_prob - reference_support).abs().max().item(),
                (coarse - reference).abs().max().item(),
            ), flush=True)
            if not self.bev_bf16:
                torch.testing.assert_close(height, reference_height, rtol=0, atol=1e-5)
                torch.testing.assert_close(support_prob, reference_support, rtol=0, atol=1e-5)

        scan_features = obs["policy"][:, self.closed_loop_scan].reshape(-1, 2, 51)
        feet_body = scan_features[..., :2]
        feet_xyz = torch.cat((feet_body, torch.zeros_like(feet_body[..., :1])), dim=-1)
        world = robot.root_pos_w[:, None] + quat_apply(
            robot.root_quat_w[:, None].expand(-1, 2, -1), feet_xyz
        )
        scan_yaw = yaw_quaternion(scanner.data.quat_w)
        feet_local = quat_apply_inverse(
            scan_yaw[:, None].expand(-1, 2, -1), world - scanner.data.pos_w[:, None]
        )[..., :2]
        grid_coordinate = (feet_local + feet_local.new_tensor([.30, .50])) / .05
        anchor = grid_coordinate.round().long()
        dx, dy = torch.meshgrid(torch.arange(-3, 4, device=self.device),
                                torch.arange(-3, 4, device=self.device), indexing="ij")
        x_index = anchor[..., 0, None] + dx.flatten()
        y_index = anchor[..., 1, None] + dy.flatten()
        valid = ((x_index >= 0) & (x_index < 23) & (y_index >= 0) & (y_index < 21))
        gather_index = (y_index.clamp(0, 20) * 23 + x_index.clamp(0, 22)).flatten(1)
        height_patches = height.flatten(1).gather(1, gather_index).reshape(self.num_envs, 2, 49)
        support_patches = support_prob.flatten(1).gather(1, gather_index).reshape(self.num_envs, 2, 49)
        valid = valid.reshape(self.num_envs, 2, 49)
        height_patches = torch.where(valid, (-height_patches - .5).clamp(-1, 1), 0)
        support_patches = torch.where(valid, support_patches, 0)
        foothold_height = torch.cat((feet_body, height_patches), dim=-1).flatten(1)
        foothold_support = support_patches.flatten(1)
        student = torch.cat((state_history[:, -1], foothold_height), dim=-1)
        if self.closed_loop_mode == "elev_support":
            student = torch.cat((student, foothold_support), dim=-1)
        obs = obs.clone()
        obs["student"] = student

        check_ids = (self.age >= 35).nonzero().flatten()
        if not self._bev_model_verified and len(check_ids):
            selected_depth = depth_indices[check_ids[:4]]
            selected_env = env_ids[check_ids[:4]]
            depth_debug = torch.stack(self.closed_loop_depth)[selected_depth, selected_env]
            depth_debug = depth_debug.masked_fill(strip[check_ids[:4], None], 0)
            geometry = tuple(torch.stack(values)[selected_depth, selected_env]
                             for values in zip(*self.closed_loop_geometry))
            scanner_data = scanner.data
            target = (scanner_data.ray_hits_w[..., 2] - scanner_data.pos_w[:, 2:3]).reshape(-1, 21, 33)[..., -23:]
            target_valid = torch.isfinite(target)
            coarse_height = coarse[:, -1, 0] - .5
            coarse_valid = coarse[:, -1, 1] > 0
            target = target[check_ids]
            target_valid = target_valid[check_ids]
            coarse_height = coarse_height[check_ids]
            coarse_valid = coarse_valid[check_ids]
            height_checked = height[check_ids]
            support_checked = support_prob[check_ids]
            overlap = target_valid & coarse_valid
            coarse_mae = (coarse_height - target).abs()[overlap].mean()
            pred_mae = (height_checked - target).abs()[target_valid].mean()
            if self.bev_verify_fp32 and self.bev_bf16:
                clipped = target.clamp(-1.5, .5)
                reference_mae = (reference_height[check_ids] - clipped).abs()[target_valid].mean()
                bf16_mae = (height_checked - clipped).abs()[target_valid].mean()
                delta_cm = 100 * (bf16_mae - reference_mae).abs().item()
                print("[BEV BF16 parity] fp32_mae_cm=%.6f bf16_mae_cm=%.6f delta_cm=%.6f" % (
                    100 * reference_mae.item(), 100 * bf16_mae.item(), delta_cm,
                ), flush=True)
                if not delta_cm < .05:
                    raise RuntimeError("BF16 changed clipped online reconstruction MAE by at least 0.05 cm")
            print("[BEV-SRU alignment] coarse_visible_mae_cm=%.3f predicted_height_mae_cm=%.3f support_prob_mean=%.4f support_prob_range=[%.4f,%.4f] finite=%s" % (
                coarse_mae.item() * 100, pred_mae.item() * 100, support_checked.mean().item(),
                support_checked.min().item(), support_checked.max().item(),
                bool(torch.isfinite(height).all() and torch.isfinite(support_prob).all()),
            ), flush=True)
            self._bev_model_verified = True
            self.alignment_diagnostics = dict(coarse_mae_cm=float(coarse_mae * 100),
                                             prediction_mae_cm=float(pred_mae * 100))
            self.alignment_debug = {
                "depth_history": depth_debug.detach().cpu(),
                "coarse_bev": coarse[check_ids[:4]].detach().cpu(),
                "height_prediction": height[check_ids[:4]].detach().cpu(),
                "support_probability": support_prob[check_ids[:4]].detach().cpu(),
                "height_target": target[ :4].detach().cpu(),
                "height_valid": target_valid[:4].detach().cpu(),
                "intrinsics": geometry[0].detach().cpu(),
                "camera_quaternion_wxyz": geometry[1].detach().cpu(),
                "map_quaternion_wxyz": geometry[2].detach().cpu(),
                "camera_to_map_shift": geometry[3].detach().cpu(),
            }
        self.cached = obs
        self.closed_loop_steps += 1
        return obs

    def get_observations(self):
        if self.cached is None:
            return self.observe(super().get_observations(), self.age == 0)
        return self.cached

    def step(self, actions):
        obs, rewards, dones, extras = super().step(actions)
        self.age += 1
        return self.observe(obs, dones.reshape(-1).bool()), rewards, dones, extras

    def reset(self):
        obs, extras = super().reset()
        if hasattr(self, "age"):
            self.states.clear()
            self.closed_loop_depth.clear()
            self.closed_loop_geometry.clear()
            self.closed_loop_coarse.clear()
            self.closed_loop_steps = 0
            if self.height_targets is not None:
                self.height_targets.clear()
            obs = self.observe(obs, torch.ones_like(self.age, dtype=torch.bool))
        return obs, extras


def initialize_policy(policy, checkpoint):
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    target = policy.state_dict()
    for name, value in source.items():
        if target[name].shape == value.shape:
            target[name] = value
        elif name == "actor.0.weight" and target[name].shape[0] == value.shape[0]:
            target[name].zero_()
            target[name][:, :value.shape[1]].copy_(value)
        else:
            raise ValueError(f"Incompatible WYS parameter: {name}")
    policy.load_state_dict(target)
