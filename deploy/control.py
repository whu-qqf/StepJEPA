"""Offline G1-29 control protocol. Only the in-memory simulator consumes targets."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .g1 import DT, Q0, WYS_FROM_SDK
from .joystick import MAX_AGE, Sticks

# Tolerance only for rounding in accumulated 5 ms simulation time.
WATCHDOG = 2 * DT - 1e-10
DEMO_STOP_S = 6.5


class Phase(str, Enum):
    PASSIVE = "passive"
    ALIGN = "align"
    READY = "ready"
    POLICY = "policy"
    STOPPING = "stopping"
    CLOSED = "closed"
    FAULT = "fault"


class ControlFault(RuntimeError):
    pass


def to_sdk(joints):
    """Scatter WYS policy order to SDK PR order, preserving any trailing columns."""
    joints = np.asarray(joints)
    if joints.shape[:1] != (29,) or not np.isfinite(joints).all():
        raise ValueError("Invalid joint array")
    sdk = np.empty_like(joints)
    sdk[WYS_FROM_SDK] = joints
    return sdk


@dataclass(frozen=True)
class Target:
    seq: int
    stamp: float
    q_sdk: np.ndarray


class MockBus:
    """One packet in flight. Times are seconds on a single simulation clock."""

    def __init__(self):
        self.latest = None
        self.last_read = -np.inf
        self.writes = 0

    def send(self, packet, now):
        if packet.seq != self.writes or not np.isfinite([packet.stamp, now]).all():
            raise ControlFault("Invalid sequence or timestamp")
        if self.latest is not None and now - self.latest.stamp >= WATCHDOG:
            raise ControlFault("Mock motor watchdog")
        if self.latest is not None and packet.stamp <= self.latest.stamp:
            raise ControlFault("Replayed target")
        if now < self.last_read or not 0 <= now - packet.stamp < WATCHDOG:
            raise ControlFault("Stale or future target")
        if np.shape(packet.q_sdk) != (29,) or not np.isfinite(packet.q_sdk).all():
            raise ControlFault("Invalid joint target")
        self.latest = Target(packet.seq, packet.stamp, packet.q_sdk.copy())
        self.writes += 1

    def read(self, now):
        if self.latest is None or now < self.last_read or not 0 <= now - self.latest.stamp < WATCHDOG:
            raise ControlFault("Mock motor watchdog")
        self.last_read = now
        return self.latest.q_sdk.copy()


class SimControl:
    """Single episode. A fault or close requires a new instance and simulation reset."""

    def __init__(self, policy, ranges_sdk, *, limited=True):
        self.policy = policy
        self.ranges = np.asarray(ranges_sdk, dtype=float)
        if self.ranges.shape != (29, 2) or not np.isfinite(self.ranges).all():
            raise ValueError("Expected 29 finite joint ranges")
        lo, hi = self.ranges.T
        if np.any(lo >= hi) or np.any((to_sdk(Q0) < lo) | (to_sdk(Q0) > hi)):
            raise ValueError("Invalid limits or nominal posture")
        self.limited = limited
        self.bus = MockBus()
        self.phase = Phase.PASSIVE
        self.error = None
        self.transitions = [self.phase.value]

    def _enter(self, phase):
        self.phase = phase
        self.transitions.append(phase.value)

    def fault(self, message):
        if self.phase != Phase.FAULT:
            self.error = str(message)
            self.bus.latest = None
            self._enter(Phase.FAULT)
            self.policy.reset()
        raise ControlFault(self.error)

    def _require(self, *phases):
        if self.phase not in phases:
            self.fault(f"Invalid transition from {self.phase.value}")

    def align(self, measured_sdk, steps):
        self._require(Phase.PASSIVE)
        self.initial = np.array(measured_sdk, dtype=float, copy=True)
        lo, hi = self.ranges.T
        if (
            self.initial.shape != (29,)
            or not np.isfinite(self.initial).all()
            or np.any((self.initial < lo) | (self.initial > hi))
            or not isinstance(steps, int)
            or steps < 0
        ):
            self.fault("Invalid initial posture or alignment duration")
        if steps == 0 and not np.allclose(self.initial, to_sdk(Q0), atol=1e-6, rtol=0):
            self.fault("Immediate start requires nominal posture")
        self.policy.reset()
        self.align_steps = steps
        self._enter(Phase.ALIGN if steps else Phase.READY)

    def align_tick(self, now):
        self._require(Phase.ALIGN)
        u = (self.bus.writes + 1) / self.align_steps
        blend = u * u * (3 - 2 * u)
        self._send(now, self.initial + blend * (to_sdk(Q0) - self.initial))
        if self.bus.writes == self.align_steps:
            self._enter(Phase.READY)

    def start(self, measured_sdk):
        self._require(Phase.READY)
        # Offline handoff tolerance only. The loaded model sags under gravity.
        measured = np.asarray(measured_sdk)
        if measured.shape != (29,) or not np.allclose(measured, to_sdk(Q0), atol=0.2, rtol=0):
            self.fault("Posture did not settle near nominal")
        self._enter(Phase.POLICY)

    def stop(self):
        self._require(Phase.POLICY)
        self._enter(Phase.STOPPING)

    def close(self):
        self._require(Phase.READY, Phase.POLICY, Phase.STOPPING)
        self.bus.latest = None
        self._enter(Phase.CLOSED)

    def _send(self, now, target):
        try:
            self.bus.send(Target(self.bus.writes, now, target), now)
        except ControlFault as exc:
            self.fault(exc)

    def read(self, now):
        self._require(Phase.ALIGN, Phase.READY, Phase.POLICY, Phase.STOPPING)
        try:
            return self.bus.read(now)
        except ControlFault as exc:
            self.fault(exc)

    def step(self, now, depth, state, command, *, state_t, depth_t, command_t, enabled=True):
        self._require(Phase.POLICY, Phase.STOPPING)
        if not enabled:
            self.fault("Enable released")
        for name, stamp, age in (
            ("state", state_t, 2 * DT),
            ("depth", depth_t, 0.15),
            ("command", command_t, MAX_AGE),
        ):
            if not 0 <= now - stamp <= age:
                self.fault(f"Invalid {name} timestamp")
        try:
            command = np.asarray(command, dtype=float)
            if (
                command.shape != (3,)
                or not np.isfinite(command).all()
                or np.any(command < [0, -0.2, -1])
                or np.any(command > [1, 0.2, 1])
            ):
                raise ValueError("Command outside joystick range")
            if self.phase == Phase.STOPPING:
                command = np.zeros(3)
            if not np.any(depth[18:, 16:48] > 0):
                raise ValueError("Empty depth crop")
            out = self.policy.propose(depth, state, command)
            action = out["action"]
            if action.shape != (29,) or not np.isfinite(action).all():
                raise ValueError("Invalid policy action")
            if any(not np.isfinite(x).all() for x in out.values()):
                raise ValueError("Nonfinite policy output")
            raw = to_sdk(Q0 + 0.25 * action)
            bounded = np.clip(raw, *self.ranges.T)
            self._send(now, bounded if self.limited else raw)
            # Training observes the previous action_manager.action, before joint drives.
            self.policy.commit(action)
            return dict(
                **out,
                command=command,
                phase=self.phase.value,
                target_raw_sdk=raw,
                target_sdk=self.bus.latest.q_sdk.copy(),
                outside_sdk=(raw != bounded),
            )
        except (ValueError, RuntimeError, FloatingPointError, TypeError, IndexError) as exc:
            self.fault(exc)


def demo_sticks(t):
    """Synthetic remote samples at policy ticks. No ROS or joystick required."""
    if t < 2.0:
        return Sticks(0, 0.64, 0)
    if t < 3.5:
        return Sticks(0, 0, 0)
    if t < 5.5:
        return Sticks(0, 0.46, -0.55)
    if t < DEMO_STOP_S:
        return Sticks(0, 0.64, 0)
    return Sticks(0, 0, 0)
