"""Shared G1-29 observation and kinematics contract. No motor I/O."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .calibration import K64 as K64, K_CROP
from .observations import hiking_depth, hiking_depth_np, pack_states, pack_states_np
from .stepjepa.fast_runtime import FastStepJEPARuntime
from .stepjepa.runtime import StepJEPARuntime

BUNDLE = Path(__file__).resolve().parent / "stepjepa" / "weights"
DT = 0.02
# Unitree G1JointIndex in PR (pitch/roll joint, not parallel motor) coordinates.
LEGS = "hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll".split()
ARMS = "shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw".split()
SDK_NAMES = tuple(
    [f"{side}_{joint}_joint" for side in ("left", "right") for joint in LEGS]
    + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
    + [f"{side}_{joint}_joint" for side in ("left", "right") for joint in ARMS]
)
# IsaacLab scene["robot"].joint_names == action_manager.get_term("joint_pos")._joint_names
WYS_FROM_SDK = np.array(
    [
        0,
        6,
        12,
        1,
        7,
        13,
        2,
        8,
        14,
        3,
        9,
        15,
        22,
        4,
        10,
        16,
        23,
        5,
        11,
        17,
        24,
        18,
        25,
        19,
        26,
        20,
        27,
        21,
        28,
    ]
)
NAMES = tuple(SDK_NAMES[i] for i in WYS_FROM_SDK)
Q0 = np.array(
    [-0.18, 0, 0, 0.4, -0.22, 0] * 2
    + [0] * 3
    + [0.2, 0.2, 0, 0.6, 0, 0, 0]
    + [0.2, -0.2, 0, 0.6, 0, 0, 0],
    dtype=np.float32,
)[WYS_FROM_SDK]
def rotation(wxyz):
    q = np.asarray(wxyz, dtype=float)
    if q.shape != (4,) or not abs(np.linalg.norm(q) - 1) < 0.02:
        raise ValueError("Expected a unit WXYZ quaternion")
    return Rotation.from_quat(np.roll(q, -1))


@dataclass(frozen=True)
class Head:
    """Nominal training extrinsic, camera FLU relative to torso_link."""

    xyz: tuple = (0.0487988662332928, 0.01, 0.4378029937970051)
    wxyz: tuple = (0.9135367613482678, 0.004363309284746571, 0.4067366430758002, 0.0)


@dataclass
class State:
    base: Rotation  # pelvis to world
    angular: np.ndarray  # pelvis frame
    linear: np.ndarray  # pelvis frame
    q: np.ndarray  # WYS order
    dq: np.ndarray

    def torso(self):
        yaw, roll, pitch = self.q[[2, 5, 8]]
        rz = self.base * Rotation.from_euler("z", yaw)
        offset = rz.apply([-0.0039635, 0, 0.044])
        return rz * Rotation.from_euler("XY", [roll, pitch]), offset

    def geometry(self, head):
        torso, offset = self.torso()
        forward = torso.as_matrix()[:, 0]
        world_to_map = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
        level = world_to_map * torso
        camera = level * rotation(head.wxyz)
        affine = np.column_stack(
            ((world_to_map * self.base).as_matrix()[:2, :2], -world_to_map.apply(offset)[:2])
        )
        return np.roll(camera.as_quat(), 1), level.apply(head.xyz), affine


def decode_lowstate(msg, linear):
    if len(msg.motor_state) < 29 or getattr(msg, "mode_pr", 0) != 0:
        raise ValueError("Expected G1-29 pitch/roll (PR) joint coordinates")
    imu = msg.imu_state
    joints = np.array([(msg.motor_state[i].q, msg.motor_state[i].dq) for i in WYS_FROM_SDK])
    return State(rotation(imu.quaternion), np.array(imu.gyroscope), linear, *joints.T)


class Inference:
    def __init__(self, device, delay, head=Head(), *, fast=None):
        self.device = torch.device(device)
        self.fast = self.device.type == "cuda" if fast is None else bool(fast)
        manifest = BUNDLE / "manifest.json"
        if self.fast and manifest.is_file() and json.loads(manifest.read_text()).get("mode") == "bev_full":
            self.fast = False
        runtime_cls = FastStepJEPARuntime if self.fast else StepJEPARuntime
        self.runtime = runtime_cls(BUNDLE, device=device, depth_delay_frames=delay)
        self.head = head
        self.reset()

    def reset(self):
        self.runtime.reset()
        self.previous = np.zeros(29, dtype=np.float32)

    def warmup(self, steps=4):
        """Warm CUDA kernels before a live control loop. Does not change policy state."""
        if self.fast:
            self.runtime.warmup(steps)
        self.reset()

    def step(self, metres, state, command, camera_state=None):
        out = self.propose(metres, state, command, camera_state)
        self.commit(out["action"])
        return out

    def commit(self, action):
        self.previous = np.asarray(action, dtype=np.float32).copy()

    @torch.inference_mode()
    def propose(self, metres, state, command, camera_state=None):
        """Advance perception once. Commit the accepted action or reset before reuse."""
        # State for the camera transform is sampled at exposure, not arrival.
        q, t, affine = state.geometry(self.head)
        if camera_state is not None:
            q, t, _ = camera_state.geometry(self.head)
        if self.fast:
            depth = hiking_depth_np(metres)
            actor, fpm = pack_states_np(
                state.linear,
                state.angular,
                state.base.inv().apply([0, 0, -1]),
                state.q,
                state.dq,
                self.previous,
                command,
                Q0,
                np.zeros_like(Q0),
            )
        elif self.runtime.bev_full:
            depth = hiking_depth(metres)
            actor = torch.as_tensor(np.concatenate((
                state.linear, state.angular, state.base.inv().apply([0, 0, -1]),
                state.q, state.dq, self.previous, command,
            )), dtype=torch.float32)
            fpm = None
        else:
            depth = hiking_depth(metres)
            actor, fpm = pack_states(
                state.linear,
                state.angular,
                state.base.inv().apply([0, 0, -1]),
                state.q,
                state.dq,
                self.previous,
                command,
                Q0,
                np.zeros_like(Q0),
            )
        out = self.runtime.step(depth, actor, fpm, K_CROP, q, t, affine)
        if self.fast:
            return {name: x.numpy() for name, x in out.items() if name != "actor_observation"}
        return {name: x.cpu().numpy() for name, x in out.items() if name != "actor_observation"}
