"""WYS PPO observations with online elevation reconstruction."""
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from fpm.depth_geometry import yaw_quaternion
from fpm.vecenv import FiniteRslRlVecEnvWrapper
from jepa_elevation.hiking_camera import delayed_observation
from jepa_elevation.wys_map_input import WYSReconstruction, foothold_observation


class ElevPolicyEnv(FiniteRslRlVecEnvWrapper):
    def __init__(self, env, checkpoint, vision, *, distillation=False, gated_fpm=False, wys_patches=False, full_height=False, **kwargs):
        self.cached = None
        self.distillation = distillation
        self.gated_fpm = gated_fpm
        self.wys_patches = wys_patches
        self.full_height = full_height
        self.evaluation_occlusion = None
        self.fixed_episode_occlusion = False
        self.evaluation_height_outage = False
        self.evaluation_depth_outage = False
        self.evaluation_reference_height = False
        super().__init__(env, **kwargs)
        self.reconstruction = WYSReconstruction(checkpoint, self.unwrapped)
        self.reconstruction.model.requires_grad_(False)
        self.depth_term, self.depth_params = delayed_observation(self.unwrapped)
        self.vision = vision
        self.age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.offsets = self.age.new_tensor(self.reconstruction.offsets)
        self.states = []
        self.height_targets = None
        if gated_fpm:
            self.strip = torch.zeros((self.num_envs, 18, 32), device=self.device, dtype=torch.bool)

    @torch.no_grad()
    def observe(self, obs, reset):
        env = self.unwrapped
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
            strips = mask_random_half(torch.ones_like(self.strip)[:, None, None])[:, 0, 0]
            masked = torch.rand(self.num_envs, device=self.device) < 0.5
            if self.fixed_episode_occlusion or self.evaluation_occlusion is not None:
                resample = reset
            if self.evaluation_occlusion is not None:
                masked.fill_(self.evaluation_occlusion == 50)
            self.strip[resample] = (~strips & masked[:, None, None])[resample]
            depth = depth.masked_fill(self.strip[:, None], 0)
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
            if self.fixed_episode_occlusion or self.evaluation_occlusion is not None:
                outage.fill_(-1)
            visual = depth[:, -1].flatten(1).masked_fill(((outage == 0) | self.evaluation_depth_outage)[:, None], 0)
            if self.wys_patches:
                patches = foothold_observation(height, feet, local[..., :2], mask_outside=True)
                patches = torch.where(patches.isfinite(), patches.clamp(-1, 1), float("nan"))
                height_unavailable = (outage == 1) | self.evaluation_height_outage
                patches = patches.masked_fill(height_unavailable[:, None], float("nan"))
                inputs = (visual, state[:, -1], patches)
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
