"""Adapt the official MoRE high-knees export to Isaac Lab traversal."""
import math
import xml.etree.ElementTree as ET

import gymnasium as gym
import torch
import torch.nn.functional as F
import yaml
from isaaclab import sim
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.sensors import TiledCameraCfg

from fpm.vecenv import FiniteRslRlVecEnvWrapper


def make_more_policy(task, cfg, root, device, visible):
    deploy = root / "deploy/deploy_mujoco"
    settings = yaml.safe_load((deploy / "configs/g1_16dof_resi_moe.yaml").read_text())
    assets = root / "resources/robots/g1"
    model = "g1_16dof_lock_wrist_new_feet"
    xml = ET.parse(assets / f"{model}.xml")
    joints = [motor.attrib["joint"] for motor in xml.findall("actuator/motor")]
    effort_limits = {
        "a__" + name: float(xml.find(f".//joint[@name='{name}']").attrib["actuatorfrcrange"].split()[1])
        for name in joints
    }
    joints = ["a__" + name for name in joints]  # URDF importer names drives from transmissions.
    robot_cfg = cfg.scene.robot
    spawn = robot_cfg.spawn
    robot_cfg.spawn = sim.UrdfFileCfg(
        asset_path=str(assets / f"{model}.urdf"), fix_base=False,
        merge_fixed_joints=True, activate_contact_sensors=True,
        rigid_props=spawn.rigid_props,
        articulation_props=spawn.articulation_props.replace(enabled_self_collisions=False),
        joint_drive=sim.UrdfConverterCfg.JointDriveCfg(
            gains=sim.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)),
    )
    robot_cfg.init_state = robot_cfg.init_state.replace(
        pos=(0., 0., 0.9), joint_pos=dict.fromkeys(joints, 0.), joint_vel={".*": 0.},
    )
    robot_cfg.actuators = {"more": IdealPDActuatorCfg(
        joint_names_expr=joints, effort_limit=effort_limits, effort_limit_sim=effort_limits,
        armature=0.01, friction=0.1,
        stiffness=dict(zip(joints, settings["kps"])), damping=dict(zip(joints, settings["kds"])),
    )}
    cfg.actions.joint_pos.joint_names = joints
    cfg.actions.joint_pos.use_default_offset = False
    cfg.actions.joint_pos.scale = settings["action_scale"]
    cfg.events.default_joint_pos_offset = None
    cfg.events.base_com = None
    for name in vars(cfg.rewards):
        setattr(cfg.rewards, name, None)
    cfg.observations.policy.foothold_scan = None
    cfg.observations.critic.foothold_scan = None
    cfg.sim.dt = settings["simulation_dt"]
    cfg.decimation = settings["control_decimation"]
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.device = device

    camera = xml.find(".//camera[@name='depth_cam']").attrib
    pitch = float(camera["euler"].split()[1])
    focal_length = 1.
    cfg.scene.depth_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis/depth_cam",
        update_period=0., width=64, height=64, data_types=["distance_to_image_plane"],
        spawn=sim.PinholeCameraCfg(
            focal_length=focal_length,
            horizontal_aperture=2 * focal_length * math.tan(math.radians(float(camera["fovy"])) / 2),
            clipping_range=(0.01, 10.),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=tuple(map(float, camera["pos"].split())),
            rot=(math.cos(pitch / 2), 0., math.sin(pitch / 2), 0.),
            convention="opengl",
        ),
    )
    env = FiniteRslRlVecEnvWrapper(gym.make(task, cfg=cfg))
    raw = env.unwrapped
    robot = raw.scene["robot"]
    action_names = raw.action_manager.get_term("joint_pos")._joint_names
    joint_order = [robot.joint_names.index(name) for name in joints]
    action_order = [joints.index(name) for name in action_names]
    checkpoint = root / settings["policy_path"]
    actor = torch.jit.load(str(checkpoint), map_location=device).eval()

    n = raw.num_envs
    tensor = lambda values: torch.tensor(values, device=device, dtype=torch.float32)
    defaults = tensor(settings["default_angles"])
    command_scale = tensor(settings["cmd_scale"])
    gait = tensor(settings["gait_cmd"]).expand(n, -1)
    last_action = torch.zeros(n, len(joints), device=device)
    history = torch.zeros(n, settings["obs_history_len"], settings["num_obs"] - gait.shape[1], device=device)
    depth = torch.zeros(n, settings["depth_buffer_len"], 64, 64, device=device)
    left, top, right, bottom = settings["crop_size"]
    near, far = settings["depth_near_clip"], settings["depth_far_clip"]

    def policy(_obs):
        age = raw.episode_length_buf
        fresh = age == 0
        history[fresh] = 0
        last_action[fresh] = 0
        update = age % settings["cam_update_interval"] == 0
        image = raw.scene["depth_camera"].data.output["distance_to_image_plane"][..., 0]
        image = torch.rot90(image, 1, dims=(-2, -1))
        image = (image.clamp(near, far) - near) / (far - near) - 0.5
        image = F.interpolate(image[:, None, top:-bottom, left:-right], (64, 64),
                              mode="bilinear", align_corners=False)
        valid = F.interpolate(visible[:, 0].float(), (64, 64), mode="nearest").bool()
        image = image.masked_fill(~valid, 0)
        depth[update] = torch.cat((depth[update, 1:], image[update]), dim=1)
        depth[fresh] = image[fresh].expand(-1, depth.shape[1], -1, -1)
        raw.command_manager.get_term("base_velocity")._update_command()
        state = torch.cat((
            raw.command_manager.get_command("base_velocity") * command_scale,
            robot.data.root_ang_vel_b * settings["ang_vel_scale"],
            robot.data.projected_gravity_b,
            (robot.data.joint_pos[:, joint_order] - defaults) * settings["dof_pos_scale"],
            robot.data.joint_vel[:, joint_order] * settings["dof_vel_scale"],
            last_action,
        ), dim=1)
        history[:, :-1] = history[:, 1:].clone()
        history[:, -1] = state
        last_action.copy_(actor(torch.cat((gait, state), dim=1), history, depth[:, 7:9]))
        return (last_action + defaults / settings["action_scale"])[:, action_order]

    return env, policy, str(checkpoint)
