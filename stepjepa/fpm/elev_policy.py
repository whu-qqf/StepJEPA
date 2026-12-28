"""WYS PPO observations with online elevation reconstruction."""
import os
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from fpm.depth_geometry import inverse, rotate, yaw_quaternion
from fpm.bev_sru import load_frozen_bev, project_bev
from fpm.vecenv import FiniteRslRlVecEnvWrapper
from fpm.hiking_camera import delayed_observation
from fpm.observation_history import HISTORY_OFFSETS, mask_random_half


class ElevPolicyEnv(FiniteRslRlVecEnvWrapper):
    def __init__(
        self, env, *, bev_checkpoint=None, closed_loop_mode=None,
        actor_state_noise=False, wys_observation_noise=False, wys_actor_encoding=False,
        action_delay_steps=0, camera_jitter=False, equivariant_fpm=False, **kwargs,
    ):
        if closed_loop_mode not in ("elev_support", "elev_only", "depth8_only", "bev_full"):
            raise ValueError("A supported closed-loop student mode is required")
        if action_delay_steps < 0:
            raise ValueError("action_delay_steps must be nonnegative")
        if camera_jitter:
            raise ValueError("Camera extrinsic jitter is disabled until calibrated ranges are specified")
        if closed_loop_mode == "bev_full" and equivariant_fpm:
            raise ValueError("bev_full excludes equivariant_fpm")
        self.cached = None
        self.closed_loop_mode = closed_loop_mode
        self.equivariant_fpm = bool(equivariant_fpm)
        self.actor_state_noise = bool(actor_state_noise)
        self.wys_observation_noise = bool(wys_observation_noise)
        self.wys_actor_encoding = bool(wys_actor_encoding or wys_observation_noise)
        if self.actor_state_noise and self.wys_actor_encoding:
            raise ValueError("Choose actor_state_noise or wys_observation_noise, not both")
        if self.wys_observation_noise:
            from fpm.env_cfg import ObservationsCfg
            # Separate instance: Isaac Lab clears noise on the clean teacher group.
            self.wys_terms = ObservationsCfg.PolicyCfg()
        self.action_delay_steps = int(action_delay_steps)
        self.camera_jitter = bool(camera_jitter)
        self.evaluation_occlusion = None
        super().__init__(env, **kwargs)
        self.depth_term, self.depth_params = delayed_observation(self.unwrapped)
        self.age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.offsets = self.age.new_tensor(HISTORY_OFFSETS)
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
        if self.equivariant_fpm:
            self._prev_fpm_state = None
            self._fpm_age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self._eq_fpm = None
            self._fpm_verified = False
        self.action_delay = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.requested_action = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        if closed_loop_mode != "depth8_only" and bev_checkpoint is None:
            raise ValueError("BEV-SRU checkpoint is required for elevation students")
        if closed_loop_mode != "depth8_only":
            self.bev_model = load_frozen_bev(bev_checkpoint, self.device)
            self._bev_project = project_bev
            self._bev_model_verified = False
        if closed_loop_mode != "bev_full":
            self._find_closed_loop_scan()
        teacher_corruption = bool(self.unwrapped.cfg.observations.policy.enable_corruption)
        if self.actor_state_noise or self.wys_observation_noise or self.wys_actor_encoding or self.action_delay_steps:
            if teacher_corruption:
                raise RuntimeError("Teacher policy corruption must be disabled when student-side DR is enabled")
            scan = self.unwrapped.cfg.observations.policy.foothold_scan
            if scan.noise is not None:
                raise RuntimeError("Teacher foothold observation noise must be disabled")
            if any(scan.params.get(k) != (0.0, 0.0) for k in ("xy_drift_range", "z_drift_range")):
                raise RuntimeError("Teacher foothold drift must be disabled")
        print(
            "[DR CONFIG] teacher_corruption=%s foothold_scan_noise=%s actor_state_noise=%s "
            "wys_observation_noise=%s wys_actor_encoding=%s "
            "action_delay_steps=%d camera_jitter=%s closed_loop_state_clean=True" % (
                teacher_corruption,
                self.unwrapped.cfg.observations.policy.foothold_scan.noise is not None,
                self.actor_state_noise, self.wys_observation_noise, self.wys_actor_encoding,
                self.action_delay_steps, self.camera_jitter,
            ), flush=True,
        )
        seed = self.unwrapped.cfg.seed
        self.strip_rng = torch.Generator(device=self.device).manual_seed(
            torch.initial_seed() if seed is None else seed
        )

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
        return self._observe_closed_loop(obs, reset)

    @torch.no_grad()
    def _observe_closed_loop(self, obs, reset):
        env = self.unwrapped
        reset = reset.bool()
        self._resample_domain_randomization(reset)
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
                zeros = torch.zeros((int(reset.sum()), 1, 1, 18, 32), device=self.device)
                ones = torch.ones_like(zeros)
                sampled = (mask_random_half(ones, generator=self.strip_rng) == 0)[:, 0, 0]
                use_strip = torch.rand(int(reset.sum()), device=self.device, generator=self.strip_rng) < .5
            else:
                zeros = torch.zeros((int(reset.sum()), 1, 1, 18, 32), device=self.device)
                ones = torch.ones_like(zeros)
                sampled = (mask_random_half(ones, generator=self.strip_rng) == 0)[:, 0, 0]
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
            actor_state = state_history[:, -1]
            actor_state = self._actor_state_for_student(
                actor_state, robot.default_joint_pos, robot.default_joint_vel
            )
            student = torch.cat((actor_state, depth_history.flatten(1)), dim=-1)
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
        if getattr(self, "field_scan", None) is not None:
            self.field_scan(height, scanner)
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

        actor_state = state_history[:, -1]
        actor_state = self._actor_state_for_student(
            actor_state, robot.default_joint_pos, robot.default_joint_vel
        )
        if self.closed_loop_mode == "bev_full":
            bev_map = torch.stack(((-height - .5).clamp(-1, 1), support_prob), dim=1)
            student = torch.cat((actor_state, bev_map.flatten(1)), dim=-1)
        else:
            student = self._patch_student(obs, reset, robot, scanner, height, support_prob, actor_state)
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

    def _patch_student(self, obs, reset, robot, scanner, height, support_prob, actor_state):
        env = self.unwrapped
        scan_features = obs["policy"][:, self.closed_loop_scan].reshape(-1, 2, 51)
        feet_body = scan_features[..., :2]
        if self.equivariant_fpm:
            if self._eq_fpm is None:
                from fpm.mdp.observations import current_foot_model
                from fpm.student_symmetry import EquivariantFoothold
                self._eq_fpm = EquivariantFoothold(current_foot_model())
            current = env.observation_manager._obs_buffer["system_state"]
            fpm_input = current if self._prev_fpm_state is None else torch.where(
                reset[:, None], current, self._prev_fpm_state)
            self._prev_fpm_state = current.clone()
            feet_body = self._eq_fpm(fpm_input).reshape(-1, 2, 2)
            if not self._fpm_verified:
                valid_fpm = (self._fpm_age >= 1) & ~reset
                self._fpm_age.add_(1).masked_fill_(reset, 0)
                if valid_fpm.any():
                    expected = self._eq_fpm.base_fpm(fpm_input).reshape(-1, 2, 2)
                    torch.testing.assert_close(expected[valid_fpm], scan_features[valid_fpm, ..., :2], rtol=0, atol=1e-5)
                    self._fpm_verified = True
                    print("[FPM PARITY] passed", flush=True)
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
        student = torch.cat((actor_state, foothold_height), dim=-1)
        if self.closed_loop_mode == "elev_support":
            student = torch.cat((student, foothold_support), dim=-1)
        return student

    def step(self, actions):
        if self.action_delay_steps:
            applied_actions = torch.where(self.action_delay[:, None] == 0, actions, self.requested_action)
            self.requested_action.copy_(actions)
        else:
            applied_actions = actions
        obs, rewards, dones, extras = super().step(applied_actions)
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
            if self.equivariant_fpm:
                self._prev_fpm_state = None
                self._fpm_age.zero_()
            obs = self.observe(obs, torch.ones_like(self.age, dtype=torch.bool))
        return obs, extras

    @torch.no_grad()
    def _resample_domain_randomization(self, reset):
        if not reset.any():
            return
        ids = reset.nonzero(as_tuple=False).flatten()
        if self.action_delay_steps:
            self.action_delay[ids] = torch.randint(
                0, self.action_delay_steps + 1, (len(ids),), device=self.device
            )
        else:
            self.action_delay[ids] = 0
        self.requested_action[ids] = 0.0

    @staticmethod
    def _corrupt_body_state(state):
        state = state.clone()
        state[:, 0:3] += torch.rand_like(state[:, 0:3]) * .20 - .10
        state[:, 3:6] += torch.rand_like(state[:, 3:6]) * .10 - .05
        state[:, 6:9] += torch.rand_like(state[:, 6:9]) * .06 - .03
        state[:, 9:38] += torch.rand_like(state[:, 9:38]) * .02 - .01
        state[:, 38:67] += torch.rand_like(state[:, 38:67]) * .40 - .20
        return state

    def _wys_actor_state(self, state, default_joint_pos, default_joint_vel):
        """Apply the WYS policy observation corruption and feature scales.

        The clean state retained in ``self.states`` is the input to BEV-SRU and
        Ego-Warp.  This copy is used only by the student actor.  Noise is
        sampled in the physical units used by WYS, then the angular velocity
        and joint velocity blocks receive the original WYS observation scales.
        """
        state = state.clone()
        state[:, 9:38] -= default_joint_pos
        state[:, 38:67] -= default_joint_vel
        if self.wys_observation_noise:
            terms = self.wys_terms
            for start, end, term in ((0, 3, terms.base_lin_vel), (3, 6, terms.base_ang_vel),
                                     (6, 9, terms.projected_gravity), (9, 38, terms.joint_pos),
                                     (38, 67, terms.joint_vel)):
                state[:, start:end] = term.noise.func(state[:, start:end], term.noise)
        state[:, 3:6] *= 0.2
        state[:, 38:67] *= 0.05
        state[:, 67:96].clamp_(-10.0, 10.0)
        return state

    def _actor_state_for_student(self, state, default_joint_pos, default_joint_vel):
        if self.wys_actor_encoding:
            return self._wys_actor_state(state, default_joint_pos, default_joint_vel)
        if self.actor_state_noise:
            return self._corrupt_body_state(state)
        return state
