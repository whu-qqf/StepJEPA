"""Adapter for the specific Instinct Onboard G1 TorsoBase stand export.

Public joint vectors are always in StepJEPA (WYS) order, in radians.
Load the bundled stand_onboard ZIP or an original export directory.
"""

from collections import deque
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .g1 import NAMES, Q0

# G1_29Dof_TorsoBase.sim_joint_names and signs from instinct_onboard/robot_cfgs.py.
ORDER = [
    "shoulder_pitch",
    "waist_pitch",
    "shoulder_roll",
    "waist_roll",
    "shoulder_yaw",
    "waist_yaw",
    "elbow",
    "hip_pitch",
    "wrist_roll",
    "hip_roll",
    "wrist_pitch",
    "hip_yaw",
    "wrist_yaw",
    "knee",
    "ankle_pitch",
    "ankle_roll",
]
HIKING_NAMES = tuple(
    f"{prefix}{joint}_joint"
    for joint in ORDER
    for prefix in ([""] if joint.startswith("waist") else ["left_", "right_"])
)
INDEX = np.array([NAMES.index(name) for name in HIKING_NAMES])
SIGN = np.array([-1 if n.startswith("waist") else 1 for n in HIKING_NAMES], np.float32)
# These actions and offsets belong only to stand_onboard/params/env.yaml.
GAIN = {
    "hip_pitch": 0.5475464652142303,
    "hip_yaw": 0.5475464652142303,
    "waist_yaw": 0.5475464652142303,
    "hip_roll": 0.3506614663788243,
    "knee": 0.3506614663788243,
    "wrist_pitch": 0.07450087032950714,
    "wrist_yaw": 0.07450087032950714,
}
SCALE = np.array(
    [
        GAIN.get(j, 0.43857731392336724)
        for j in ORDER
        for _ in range(1 if j.startswith("waist") else 2)
    ],
    np.float32,
)
DEFAULT = Q0.copy()
for i, name in enumerate(NAMES):
    for joint, angle in (
        ("hip_pitch", -0.312),
        ("knee", 0.669),
        ("ankle_pitch", -0.363),
    ):
        if name.endswith(f"_{joint}_joint"):
            DEFAULT[i] = angle
BUNDLE = Path(__file__).with_name("stand_onboard.zip")
HASHES = {
    "actor.onnx": "270b1333583acbd8d8009b162d09c17db29dfa7fc8fc91bae9aa076ca5c9f14d",
    "0-depth_encoder.onnx": "d0ff357afe47065d9c64e5f465e51ac704a5dccd729890b1eb49fc10887c01d2",
}


def torso_imu(state):
    """Convert pelvis angular velocity to torso axes including all three joint rates."""
    torso_base = getattr(state, "torso_base", None)
    torso_angular = getattr(state, "torso_angular", None)
    if torso_base is not None and torso_angular is not None:
        omega = np.asarray(torso_angular, dtype=np.float32)
        if omega.shape != (3,) or not np.isfinite(omega).all():
            raise ValueError("Invalid torso IMU angular velocity")
        return omega, torso_base.inv().apply([0.0, 0.0, -1.0])
    torso, _ = state.torso()
    yaw, roll, _ = state.q[[2, 5, 8]]
    dy, dr, dp = state.dq[[2, 5, 8]]
    # Z-X-Y joint axes, expressed in pelvis coordinates.
    c, s = np.cos(yaw), np.sin(yaw)
    relative = np.array(
        [
            dr * c - dp * s * np.cos(roll),
            dr * s + dp * c * np.cos(roll),
            dy + dp * np.sin(roll),
        ]
    )
    omega = torso.inv().apply(state.base.apply(state.angular + relative))
    return omega, torso.inv().apply([0.0, 0.0, -1.0])


def encode_action(target):
    return (target - DEFAULT)[INDEX] * SIGN / SCALE


def decode_action(action):
    q = DEFAULT.copy()
    q[INDEX] += action * SCALE * SIGN
    return q


def verified_weights(source=BUNDLE):
    """Read only the two named graphs. Never extract archive paths or parse YAML."""
    source = Path(source)
    if source.is_dir():
        graphs = {name: (source / "exported" / name).read_bytes() for name in HASHES}
    else:
        with ZipFile(source) as archive:
            graphs = {}
            for name in HASHES:
                member = f"stand_onboard/exported/{name}"
                if (
                    archive.namelist().count(member) != 1
                    or archive.getinfo(member).file_size > 4 * 1024 * 1024
                ):
                    raise ValueError(f"Invalid stand_onboard member: {name}")
                graphs[name] = archive.read(member)
    for name, blob in graphs.items():
        if sha256(blob).hexdigest() != HASHES[name]:
            raise ValueError(f"Unexpected stand_onboard weight: {name}")
    return graphs


class Stand:
    def __init__(self, directory=BUNDLE):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1

        graphs = verified_weights(directory)

        def load(name):
            return ort.InferenceSession(
                graphs[name], sess_options=options, providers=["CPUExecutionProvider"]
            )

        self.actor = load("actor.onnx")
        # ParkourStandAgent passes zeros through the depth encoder. Its biases matter.
        zeros = np.zeros((1, 8, 18, 32), dtype=np.float32)
        self.latent = load("0-depth_encoder.onnx").run(None, {"input": zeros})[0][0]
        self.history = deque(maxlen=8)

    def reset(self):
        self.history.clear()

    def target(self, state, previous):
        omega, gravity = torso_imu(state)
        frame = np.concatenate(
            (
                omega * 0.25,
                gravity,
                np.zeros(3),
                (state.q - DEFAULT)[INDEX] * SIGN,
                state.dq[INDEX] * SIGN * 0.05,
                encode_action(previous),
            )
        ).astype(np.float32)
        if frame.shape != (96,) or not np.isfinite(frame).all():
            raise ValueError("Invalid stand observation")
        if not self.history:
            self.history.extend([frame] * 7)
        self.history.append(frame)
        # Instinct stacks time separately per observation term, oldest first.
        terms = np.split(np.stack(self.history), [3, 6, 9, 38, 67], axis=1)
        obs = np.concatenate([term.ravel() for term in terms] + [self.latent])
        action = self.actor.run(None, {"input": obs[None]})[0][0]
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Invalid stand action")
        return decode_action(action)


class Handoff:
    """Keep both histories current, interpolating only physical joint targets."""

    def __init__(self, stand):
        self.stand = stand
        self.reset()

    def reset(self):
        self.stand.reset()
        # Instinct enters stand with the cold-start action history at zero,
        # which is the stand export's own default posture, not StepJEPA Q0.
        self.previous = DEFAULT.copy()
        self.weight = 0.0
        self.idle = 0
        self.model_ready = False

    def target(self, model, sample, command, walk):
        depth, state, exposure, _ = sample
        standing = self.stand.target(state, self.previous)
        if not walk and self.weight == 0.0:
            # Match Instinct's stand loop: do not add StepJEPA GPU latency to
            # pure standing control. The policy is reset and ramped in when a
            # walk transition is requested.
            self.idle += 1
            self.previous = standing
            self.model_ready = False
            return standing
        if not walk:
            command = (0.0, 0.0, 0.0)
        if walk and not self.model_ready:
            model.reset()
            self.model_ready = True
        out = model.propose(depth, state, command, exposure)
        if out["action"].shape != (29,) or any(
            not np.isfinite(v).all() for v in out.values()
        ):
            raise ValueError("Invalid policy output")
        walking = Q0 + 0.25 * out["action"]
        if walk:
            self.idle = 0
            self.weight = min(1.0, self.weight + 0.125)
        else:
            self.idle += 1
            if self.idle > 20:
                self.weight = max(0.0, self.weight - 0.125)
        alpha = self.weight**2 * (3 - 2 * self.weight)
        self.previous = (1 - alpha) * standing + alpha * walking
        model.commit(out["action"] if alpha == 1 else (self.previous - Q0) * 4)
        return self.previous
