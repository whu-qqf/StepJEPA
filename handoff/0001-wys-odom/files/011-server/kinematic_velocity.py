"""Read-only G1-29 velocity diagnostic. All vectors use pelvis axes (metres, seconds)."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .g1 import Q0, WYS_FROM_SDK
from .velocity import WIDTH

# Nominal Menagerie G1 geometry pinned in fetch_g1.py. Verify on the actual
# unit before interpreting absolute velocities. No mapping to robot_center is assumed.
IMU = np.array([0.04525, 0.0, -0.08339])
PELVIS_COM = np.array([0.0, 0.0, -0.07605])
_LEGS = np.argsort(WYS_FROM_SDK)[:12].reshape(2, 6)
_AXES = np.eye(3)[[1, 0, 2, 1, 1, 0]]
_OFFSETS = (
    np.array(
        [
            [0, 0.064452, -0.1027],
            [0, 0.052, -0.030465],
            [0.025001, 0, -0.12412],
            [-0.078273, 0.0021489, -0.17734],
            [0, -0.000094445, -0.30001],
            [0, 0, -0.017558],
        ]
    )
    * np.array([[1, 1, 1], [1, -1, 1]])[:, None, :]
)
_TILT = Rotation.from_quat([0, 0.0873386, 0, 0.996179]).as_matrix()
_SOLE = np.array(
    [
        [-0.05, 0.025, -0.035],
        [-0.05, -0.025, -0.035],
        [0.12, 0.03, -0.035],
        [0.12, -0.03, -0.035],
    ]
)


def foot_measurements(q, dq, gyro, gravity):
    """Left/right pelvis origin velocity assuming a stationary sole point.

    The support point is a soft minimum over the four sole corners. Differentiate
    each material point at its current location, not the moving contact centroid.
    Inputs are absolute WYS angles/rates, pelvis gyro and unit down direction.
    """
    angles = q[_LEGS]
    local = Rotation.from_rotvec((angles[..., None] * _AXES).reshape(-1, 3))
    local = local.as_matrix().reshape(2, 6, 3, 3)
    local[:, 1] = _TILT.T @ local[:, 1]
    local[:, 3] = _TILT @ local[:, 3]
    rot = np.empty_like(local)
    rot[:, 0] = local[:, 0]
    for j in range(1, 6):
        rot[:, j] = rot[:, j - 1] @ local[:, j]
    segments = _OFFSETS.copy()
    segments[:, 1:] = np.einsum("lfij,lfj->lfi", rot[:, :-1], segments[:, 1:])
    joints = segments.cumsum(axis=1)
    corners = joints[:, -1:, :] + _SOLE @ rot[:, -1].transpose(0, 2, 1)
    down = corners @ gravity
    depth = down.max(axis=1)
    weight = np.exp((down - depth[:, None]) / 0.004)
    point = (weight[..., None] * corners).sum(axis=1) / weight.sum(axis=1)[:, None]
    rates = np.einsum("lfij,fj->lfi", rot, _AXES) * dq[_LEGS, None]
    v = -np.cross(gyro, point) - np.cross(rates, point[:, None] - joints).sum(axis=1)
    angular = gyro + rates.sum(axis=1)
    return v, angular, depth


@dataclass
class Estimate:
    origin: np.ndarray
    com: np.ndarray
    feet: np.ndarray
    support: np.ndarray
    corrected: bool


class KinematicVelocity:
    """Causal, isotropic velocity Kalman filter at the IMU location.

    Tracking the IMU point avoids numerically differentiating gyro for lever-arm
    acceleration. Support scores are measurement weights, not measured forces.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.velocity = np.zeros(3)
        self.variance = 0.25
        self.coast = 0.0
        self.gyro = np.zeros(3)

    def step(self, x, stamp):
        x = np.asarray(x, dtype=float)
        if (
            x.shape != (WIDTH,)
            or not np.isfinite(x).all()
            or not np.isfinite(stamp)
            or abs(np.linalg.norm(x[3:6]) - 1) > 0.02
            or (self.last is not None and not 0.010 <= stamp - self.last <= 0.035)
        ):
            self.reset()
            raise ValueError(
                "Invalid 67-vector, gravity or 50 Hz timestamp; filter reset"
            )
        gyro, down, force = x[:3], x[3:6], x[6:9]
        down = down / np.linalg.norm(down)
        feet, angular, depth = foot_measurements(x[9:38] + Q0, x[38:], gyro, down)
        lever = np.cross(gyro, IMU)
        if self.last is not None:
            dt = stamp - self.last
            # Express previous velocity in the current body frame. Limit the
            # effect of impact spikes aliased into a single 50 Hz IMU sample.
            rot = Rotation.from_rotvec(-0.5 * dt * (gyro + self.gyro))
            acc = force + 9.81 * down
            acc /= max(1.0, np.linalg.norm(acc) / 12.0)
            self.velocity = rot.apply(self.velocity) + dt * acc
            # During rapid motion the 50 Hz acceleration samples are less
            # representative of the whole interval. Increase process noise.
            self.variance += ((1.8 + 0.25 * np.linalg.norm(acc)) * dt) ** 2
            self.coast += dt
        self.gyro = gyro.copy()
        self.last = stamp

        # A stationary foot should have low angular speed and agree with
        # inertial prediction. Relative height is a weak cue on steps.
        residual = feet + lever - self.velocity
        speed = np.linalg.norm(residual, axis=1)
        spin = np.linalg.norm(angular, axis=1)
        support = 1 / (1 + (spin / 1.5) ** 2)
        support /= 1 + ((depth.max() - depth) / 0.10) ** 2
        # Reopen the innovation gate after missed corrections. Otherwise
        # inertial drift can permanently exclude both stationary feet.
        sigma = np.sqrt(self.variance) + min(0.6, 2.0 * self.coast)
        support /= 1 + (speed / (0.10 + sigma)) ** 4
        if np.linalg.norm(force) < 2.0:
            support[:] = 0
        # One combined observation; both feet share gyro and encoder errors.
        corrected = bool(support.max() > 0.02)
        if corrected:
            self.coast = 0.0
            weights = support / support.sum()
            scatter = weights.prod() * np.sum((feet[0] - feet[1]) ** 2) / 3
            noise = 0.025**2 / support.max() + scatter
            gain = self.variance / (self.variance + noise)
            self.velocity += gain * (weights @ residual)
            self.variance *= 1 - gain
        origin = self.velocity - lever
        return Estimate(
            origin, origin + np.cross(gyro, PELVIS_COM), feet, support, corrected
        )


def replay(features, stamps):
    """Return diagnostic arrays from one uninterrupted 50 Hz recording."""
    if len(stamps) == 0 or np.shape(features) != (len(stamps), WIDTH):
        raise ValueError("Expected one feature row per timestamp")
    estimator = KinematicVelocity()
    rows = [estimator.step(x, t) for x, t in zip(features, stamps)]
    return dict(
        fk_origin=np.stack([r.origin for r in rows]),
        fk_com=np.stack([r.com for r in rows]),
        fk_feet=np.stack([r.feet for r in rows]),
        fk_support=np.stack([r.support for r in rows]),
        fk_corrected=np.array([r.corrected for r in rows]),
    )
