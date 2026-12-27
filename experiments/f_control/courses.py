"""Matched protocols. One rollout per instance, shared geometry and reset schedule."""

from copy import deepcopy
import itertools
import numpy as np
import torch
import trimesh
import evaluate_8m_courses as reference

SPEEDS = (0.18, 0.30, 0.50, 0.60)
FLAT = ["stand"] + [f"{kind}_{x:.2f}" for kind in ("straight", "stop") for x in SPEEDS]
ROUTES = [
    "up110",
    "up120",
    "up130",
    "down120",
    "narrow_stepping_stones",
    "concentric_gaps",
]
ORDER = ["flat", *ROUTES]
FIXED = list(itertools.product(range(5), range(5))) + [(4, -1)]


def schedule(suite, reps):
    scenes = dict(flat=FLAT, stairs=ROUTES[:4], sparse=ROUTES[4:], probe=["up120"])[
        suite
    ]
    return [
        (scene, mode, delay, strict, i)
        for scene in scenes
        for mode, delay in FIXED
        for strict in (0, 1)
        for i in range(reps)
    ]


def staircase(name):
    # The Isaac generator expects uncentred, positive tile coordinates.
    distance = int(name[-3:]) / 100
    edges = [0.0] + [2.0 + distance + 0.38 * i for i in range(4)] + [12.0]
    boxes = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        z = 0.1 * (4 - i if name.startswith("down") else i)
        boxes.append(
            trimesh.creation.box((b - a, 8.0, 0.4 + z)).apply_translation(
                ((b + a) / 2, 4, (z - 0.4) / 2)
            )
        )
    return trimesh.util.concatenate(boxes)


def configure(cfg, agent, rows):
    from isaaclab.terrains.terrain_generator import TerrainGenerator
    from isaaclab.envs.mdp.commands import (
        UniformVelocityCommand,
        UniformVelocityCommandCfg,
    )
    from isaaclab.utils import configclass
    from isaaclab.utils.math import wrap_to_pi
    from fpm.terrains import LOCOMOTION_VALIDATION_TERRAINS_CFG

    reference.SUITE = "special"

    class Generator(TerrainGenerator):
        def _generate_curriculum_terrains(self):
            for col, name in enumerate(ORDER):
                for row in range(4):
                    if name in ROUTES[:4]:
                        mesh = staircase(name)
                    else:
                        course = reference._course(
                            name, reference._difficulty(name, row)
                        )
                        mesh = reference._mesh_from_course(course)
                    self._add_sub_terrain(
                        mesh,
                        np.array([6.0, 4.0, 0.0]),
                        row,
                        col,
                        self.cfg.sub_terrains[name],
                    )

    class Command(UniformVelocityCommand):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.locked = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            scenes = [r[0] for r in rows]
            self.speed = self.vel_command_b.new_tensor(
                [
                    0.0
                    if s == "stand"
                    else 0.5
                    if s in ROUTES
                    else float(s.split("_")[1])
                    for s in scenes
                ]
            )
            self.stop = self.speed.new_tensor(
                [s.startswith("stop") for s in scenes]
            ).bool()
            self.track = self.speed.new_tensor(
                [s in ROUTES[-2:] for s in scenes]
            ).bool()
            self.goal = self.speed.new_tensor(
                [
                    2.90 if s == ROUTES[-2] else 4.90 if s == ROUTES[-1] else -0.50
                    for s in scenes
                ]
            )

        def _resample_command(self, env_ids):
            pass

        def _update_command(self):
            step = self._env.episode_length_buf
            active = (step >= 100) & (~self.stop | (step < 600)) & ~self.locked
            rel = self.robot.data.root_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
            dx, dy = self.goal - rel[:, 0], -rel[:, 1]
            yaw = self.robot.data.heading_w
            vx = (2 * (dx * yaw.cos() + dy * yaw.sin())).clamp(0.0, 0.5)
            w = (2 * wrap_to_pi(torch.atan2(dy, dx) - yaw)).clamp(-1.0, 1.0)
            self.vel_command_b.zero_()
            self.vel_command_b[:, 0] = torch.where(self.track, vx, self.speed) * active
            self.vel_command_b[:, 2] = w * active * self.track

    @configclass
    class CommandCfg(UniformVelocityCommandCfg):
        class_type: type = Command

    # Sample initial lateral offsets once per replicate. Identical across all
    # controller, delay and protection pairs. Root x is fixed even on stairs.
    y = np.random.default_rng(611).uniform(-0.025, 0.025, max(r[-1] for r in rows) + 1)
    offsets = np.array([y[r[-1]] for r in rows])

    def reset(env, env_ids):
        robot = env.scene["robot"]
        origin = env.scene.env_origins[env_ids]
        col = env.scene.terrain.terrain_types[env_ids]
        root = robot.data.default_root_state[env_ids].clone()
        root[:, :2] = origin[:, :2]
        root[:, 0] += root.new_tensor([-4.0, -4.0, -4.0, -4.0, -4.0, -2.90, -4.90])[col]
        root[:, 1] += root.new_tensor(offsets)[env_ids]
        root[:, 2] += 0.40 * (col == 4)
        robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
        robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)

    terrain = deepcopy(LOCOMOTION_VALIDATION_TERRAINS_CFG)
    template = next(iter(terrain.sub_terrains.values()))
    terrain.sub_terrains = {k: deepcopy(template) for k in ORDER}
    for item in terrain.sub_terrains.values():
        item.proportion = 1.0 / len(ORDER)
    terrain.class_type = Generator
    terrain.size = (12.0, 8.0)
    terrain.num_rows, terrain.num_cols = 4, len(ORDER)
    terrain.horizontal_scale, terrain.vertical_scale = 0.05, 0.005
    terrain.slope_threshold = None
    terrain.curriculum, terrain.use_cache = True, False
    terrain.seed = cfg.seed = agent.seed = 611
    cfg.scene.terrain.terrain_generator = terrain
    cfg.scene.terrain.max_init_terrain_level = 3
    cfg.scene.num_envs = len(rows)
    cfg.scene.terrain.debug_vis = False
    cfg.curriculum.terrain_levels = cfg.curriculum.gravity_offset_level = None
    cfg.episode_length_s = 60.0
    cfg.events.reset_base.func, cfg.events.reset_base.params = reset, {}
    cfg.events.reset_robot_joints.params.update(
        position_range=(1.0, 1.0), velocity_range=(0.0, 0.0)
    )
    cfg.events.add_base_mass = cfg.events.base_com = (
        cfg.events.default_joint_pos_offset
    ) = None
    cfg.events.physics_material.params.update(
        static_friction_range=(1.0, 1.0),
        dynamic_friction_range=(0.8, 0.8),
        restitution_range=(0.0, 0.0),
    )
    cfg.commands.base_velocity = CommandCfg(
        asset_name="robot",
        resampling_time_range=(1e9, 1e9),
        heading_command=False,
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        debug_vis=False,
        ranges=CommandCfg.Ranges(
            lin_vel_x=(0.0, 0.6), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)
        ),
    )
    return cfg


def assign(u, rows):
    t = u.scene.terrain
    t.terrain_types[:] = t.terrain_types.new_tensor(
        [ORDER.index(s) if s in ORDER else 0 for s, *_ in rows]
    )
    t.terrain_levels[:] = t.terrain_levels.new_tensor([r[-1] % 4 for r in rows])
    t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
