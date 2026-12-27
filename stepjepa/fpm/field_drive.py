"""Offline-only single-policy target shaping. No device or transport dependencies."""

import hashlib
import math
import json
from pathlib import Path

import torch

PROFILE_SHA = "b083e06c68ad2db6cb619562a5aa305ed7552bb9e1324df9c43de8835b5ef47d"
FIELDS = "lo hi kp kd error rate speed effort".split()


def profile(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROFILE_SHA:
        raise ValueError("Use the authorized offline profile from g1-handoff 0011")
    return json.loads(raw)


class FieldDrive:
    """Targets and measurements are already in radians and in action joint order.

    Inputs may be mixed across the batch for paired evaluation. No host readback
    in step(). The optional envelope is a counterfactual for the older Drive.
    """

    def __init__(
        self,
        path,
        names,
        defaults,
        dt,
        *,
        position=True,
        rate=True,
        envelope=False,
        effort=True,
    ):
        p = profile(path)
        joints = p["joints"]
        if len(names) != 29 or set(names) != set(joints) or defaults.shape[1] != 29:
            raise ValueError("Expected all 29 named PR joints exactly once")
        for key in FIELDS:
            setattr(self, key, defaults.new_tensor([joints[n][key] for n in names]))
        self.tilt, self.gyro = p["tilt"], p["gyro"]
        self.increment = self.rate * dt
        self.sent = defaults.clone()
        self.configure(position, rate, envelope, effort)

    def configure(self, position, rate, envelope, effort):
        def mask(x):
            return torch.as_tensor(
                x, device=self.sent.device, dtype=torch.bool
            ).reshape(-1, 1)

        self.position, self.slew, self.envelope, self.budget = map(
            mask, (position, rate, envelope, effort)
        )

    def reset(self, ids, defaults):
        self.sent[ids] = defaults

    def step(self, raw, q, dq):
        # rig.py clips before transmission. Fixed bounds commute with delay.
        goal = torch.where(self.position, raw.clamp(self.lo, self.hi), raw)
        self.position_hit = goal != raw
        margin = 0.9 * self.error
        demand = torch.where(self.envelope, goal.clamp(q - margin, q + margin), goal)
        self.envelope_hit = demand != goal
        delta = demand - self.sent
        self.rate_hit = self.slew & (delta.abs() > self.increment)
        limited = torch.where(
            self.slew, self.sent + delta.clamp(-self.increment, self.increment), demand
        )
        limited = torch.where(self.position, limited.clamp(self.lo, self.hi), limited)
        # Single POLICY at blend=1, orin-e-flat 380b5f8 drive.hpp:423-448.
        # The budget adjusts the position. Never issue a torque command.
        drag = self.kd * dq
        low = torch.maximum(self.lo, q + (drag - self.effort) / self.kp)
        high = torch.minimum(self.hi, q + (drag + self.effort) / self.kp)
        result = torch.where(
            self.budget & (low <= high), limited.clamp(low, high), limited
        )
        self.effort_hit = limited != result
        self.pd_fault = ((result - q) * self.kp - drag).abs() > self.effort + 1e-3
        self.sent.copy_(result)
        return result


class Protection:
    """Offline POLICY, no operator re-arm. Hard faults end strict scoring."""

    def __init__(self, drive, strict):
        self.drive = drive
        self.strict = strict
        self.latched = torch.zeros_like(strict)
        self.hard = torch.zeros_like(strict)
        self.blocked = torch.zeros_like(strict)
        self.age = torch.zeros_like(strict, dtype=torch.long)
        self.saturation = torch.zeros_like(self.age)

    def feedback(self, q, dq, torque, up, gyro, tick):
        p = self.drive
        pos = (q < p.lo - 0.01) | (q > p.hi + 0.01)
        speed = dq.abs() > p.speed
        effort = torque.abs() > p.effort
        excursion = (pos | speed | effort).any(1)
        tilt = up < math.cos(p.tilt)
        spin = gyro.norm(dim=-1) > p.gyro
        self.hard |= tilt | spin | (q.abs() > 6).any(1)
        trip = excursion & ~self.latched & self.strict & ~self.hard
        self.latched |= trip
        self.age.masked_fill_(trip, tick)
        self.blocked |= self.latched & excursion & (tick - self.age >= 100)
        return trip, pos, speed, effort, tilt, spin

    def reply(self, goal, accepted, tick, unsafe):
        saturated = ((goal <= self.drive.lo) | (goal >= self.drive.hi)).any(1)
        update = accepted & self.latched
        self.saturation.masked_fill_(update & ~saturated, 0)
        self.saturation.masked_fill_(update & saturated & (self.saturation == 0), tick)
        self.blocked |= (
            update & unsafe & (self.saturation > 0) & (tick - self.saturation >= 100)
        )
