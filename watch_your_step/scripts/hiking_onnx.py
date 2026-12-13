"""Run the supplied Hiking stair policy in the WYS evaluation environment."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnxruntime as ort
import torch
import isaaclab.sim as sim_utils
import yaml
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils.math import quat_apply_inverse

from fpm.vecenv import FiniteRslRlVecEnvWrapper
from jepa_elevation.hiking_camera import camera_cfg, delayed_observation


# Joint order from instinct_onboard/robot_cfgs.py (G1_29Dof_TorsoBase).
HIKING_JOINTS = (
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "waist_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
)


class HikingConfigLoader(yaml.SafeLoader):
    pass


HikingConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)
HikingConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:builtins.slice",
    lambda loader, node: slice(*loader.construct_sequence(node)),
)


def torso_angular_velocity(env):
    robot = env.scene["robot"]
    torso = robot.body_names.index("torso_link")
    return quat_apply_inverse(robot.data.body_quat_w[:, torso], robot.data.body_ang_vel_w[:, torso])


def torso_projected_gravity(env):
    robot = env.scene["robot"]
    torso = robot.body_names.index("torso_link")
    return quat_apply_inverse(robot.data.body_quat_w[:, torso], robot.data.GRAVITY_VEC_W)


def make_hiking_policy(task, env_cfg, model_dir, device, *, render_mode=None, evaluation_occlusion=0, urdf_path=None):
    model_dir = Path(model_dir).resolve()
    with (model_dir / "params/env.yaml").open() as stream:
        cfg = yaml.load(stream, Loader=HikingConfigLoader)
    robot_cfg = cfg["scene"]["robot"]
    urdf = Path(urdf_path) if urdf_path is not None else Path(__file__).resolve().parents[2] / (
        "superlocomotion/external/InstinctLab/source/instinctlab/instinctlab/"
        "tasks/parkour/urdf/g1_29dof_torsoBase_popsicle_with_shoe.urdf"
    )
    spawn = env_cfg.scene.robot.spawn
    env_cfg.scene.robot.spawn = sim_utils.UrdfFileCfg(
        asset_path=str(urdf), fix_base=False, merge_fixed_joints=True,
        replace_cylinders_with_capsules=True, activate_contact_sensors=True,
        rigid_props=spawn.rigid_props,
        articulation_props=spawn.articulation_props.replace(
            solver_position_iteration_count=8, solver_velocity_iteration_count=4),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)),
    )
    env_cfg.scene.robot.init_state = env_cfg.scene.robot.init_state.replace(**robot_cfg["init_state"])
    env_cfg.scene.robot.soft_joint_pos_limit_factor = robot_cfg["soft_joint_pos_limit_factor"]
    env_cfg.scene.robot.actuators = {
        name: ImplicitActuatorCfg(**{key: value for key, value in options.items() if key != "class_type"})
        for name, options in robot_cfg["actuators"].items()
    }
    env_cfg.actions.joint_pos.scale = cfg["actions"]["joint_pos"]["scale"]
    env_cfg.sim.device = device
    env_cfg.scene.depth_camera = camera_cfg()
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.policy.base_lin_vel = None
    terms = ("base_ang_vel", "projected_gravity", "velocity_commands",
             "joint_pos", "joint_vel", "actions")
    for name in terms:
        term = getattr(env_cfg.observations.policy, name)
        term.history_length = 8
        term.clip = None
    env_cfg.observations.policy.base_ang_vel.func = torso_angular_velocity
    env_cfg.observations.policy.base_ang_vel.scale = 0.25
    env_cfg.observations.policy.projected_gravity.func = torso_projected_gravity
    env_cfg.observations.policy.foothold_scan = None
    env_cfg.observations.critic.foothold_scan = None
    env = FiniteRslRlVecEnvWrapper(gym.make(task, cfg=env_cfg, render_mode=render_mode))
    sim_joints = env.unwrapped.scene["robot"].joint_names
    action_joints = env.unwrapped.action_manager.get_term("joint_pos")._joint_names
    joint_order = [sim_joints.index(name) for name in HIKING_JOINTS]
    last_action_order = [action_joints.index(name) for name in HIKING_JOINTS]
    output_order = [HIKING_JOINTS.index(name) for name in action_joints]
    print(f"[INFO] Hiking joint permutation: {joint_order}")
    depth_term, params = delayed_observation(env.unwrapped)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    encoder = ort.InferenceSession(str(model_dir / "exported/0-depth_encoder.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    actor = ort.InferenceSession(str(model_dir / "exported/actor.onnx"), options,
                                 providers=["CPUExecutionProvider"])
    if evaluation_occlusion == 50:
        from jepa_elevation.wmp_data import mask_random_half

        generator = torch.Generator(device=env.device).manual_seed(611)
        visible = mask_random_half(
            torch.ones((env.num_envs, 1, 1, 18, 32), device=env.device, dtype=torch.bool),
            generator=generator,
        )[:, 0]

    def policy(obs):
        depth_term.reset((env.unwrapped.episode_length_buf == 0).nonzero(as_tuple=False).flatten())
        depth = depth_term(env.unwrapped, **params).reshape(-1, 8, 18, 32)
        if evaluation_occlusion == 50:
            depth = depth.masked_fill(~visible, 0)
        depth_filter = getattr(policy, "evaluation_depth_filter", None)
        if depth_filter is not None:
            depth = depth_filter(depth, env.unwrapped.episode_length_buf)
        depth = depth.cpu().numpy()
        state = obs["policy"].cpu().numpy()
        prefix, joint_pos, joint_vel, last_action = np.split(state, [72, 304, 536], axis=1)
        joint_pos = joint_pos.reshape(-1, 8, 29)[:, :, joint_order].reshape(-1, 232)
        joint_vel = joint_vel.reshape(-1, 8, 29)[:, :, joint_order].reshape(-1, 232)
        last_action = last_action.reshape(-1, 8, 29)[:, :, last_action_order].reshape(-1, 232)
        state = np.concatenate((prefix, joint_pos, joint_vel, last_action), axis=1)
        actions = np.empty((len(state), 29), dtype=np.float32)
        for i in range(len(state)):
            feature, = encoder.run(None, {"input": depth[i:i + 1]})
            actor_input = np.concatenate((state[i:i + 1], feature), axis=1)
            action, = actor.run(None, {"input": actor_input})
            actions[i] = action[0]
        return torch.as_tensor(actions[:, output_order], device=env.device)

    return env, policy, str(model_dir)
