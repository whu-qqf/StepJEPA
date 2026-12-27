"""CPU-only tests and fixed continuous input comparison at 2/5 ms."""

import json
import unittest
from pathlib import Path

import numpy as np
import torch
from fpm.field_drive import FieldDrive, Protection, profile
from fpm.substep_delay import DelayedTargetQueue

ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / "inputs/profile.json"
DOC = json.loads((ROOT / "inputs/eval-inputs.json").read_text())
NAMES = DOC["wys_names"]
Q0 = torch.tensor(
    [-0.18, 0, 0, 0.4, -0.22, 0] * 2
    + [0] * 3
    + [0.2, 0.2, 0, 0.6, 0, 0, 0]
    + [0.2, -0.2, 0, 0.6, 0, 0, 0]
)[DOC["wys_from_sdk"]]


def drive(n=4, dt=0.005, **options):
    return FieldDrive(PATH, NAMES, Q0.repeat(n, 1), dt, **options)


def discretization():
    # Piecewise 50 Hz targets, identical continuous q(t) and v(t) in both replays.
    # Compare just after the integration ending at every shared 10 ms boundary.
    traces = []
    t0 = np.arange(29) * 0.37
    rows = [DOC["profile"]["joints"][name] for name in NAMES]
    lo, hi, kp, kd, effort, rate = np.array(
        [[r[k] for r in rows] for k in "lo hi kp kd effort rate".split()]
    )
    for dt in (2, 5):
        sent = Q0.numpy().astype(float)
        result = []
        for ms in range(0, 4000, dt):
            q = Q0.numpy() + 0.13 * np.sin(ms * 0.013 + t0)
            v = 1.69 * np.cos(ms * 0.013 + t0)
            a = 0.64 * np.sin((ms // 20) * 0.61 + t0)
            goal = np.clip(Q0.numpy() + a, lo, hi)
            sent = np.clip(
                sent + np.clip(goal - sent, -rate * dt / 1000, rate * dt / 1000), lo, hi
            )
            l = np.maximum(lo, q + (kd * v - effort) / kp)
            h = np.minimum(hi, q + (kd * v + effort) / kp)
            sent = np.where(l <= h, np.clip(sent, l, h), sent)
            if (ms + dt) % 10 == 0:
                result.append(sent)
        traces.append(np.stack(result))
    delta = abs(traces[0] - traces[1])
    return dict(
        samples=delta.size,
        mae=float(delta.mean()),
        p99=float(np.quantile(delta, 0.99)),
        maximum=float(delta.max()),
    )


class TestField(unittest.TestCase):
    def test_hash_and_order(self):
        with self.assertRaises(ValueError):
            profile(ROOT / "inputs/eval-inputs.json")
        p = drive()
        self.assertEqual(p.rate.unique().item(), 12.0)
        self.assertEqual(p.speed.unique().item(), 10.0)
        self.assertEqual(NAMES[9], "left_knee_joint")
        for key in ("lo", "hi", "rate", "speed", "kp", "kd", "error", "effort"):
            values = torch.tensor([DOC["profile"]["joints"][n][key] for n in NAMES])
            self.assertTrue(torch.equal(getattr(p, key), values))

    def test_substep_and_reset(self):
        p = drive()
        p.configure(
            torch.arange(4) > 0, torch.arange(4) > 1, False, torch.arange(4) > 2
        )
        q = Q0.repeat(4, 1)
        a = q + 4
        self.assertTrue(torch.equal(p.step(a, q, q * 0)[0], a[0]))
        self.assertTrue(torch.equal(p.sent[1], p.hi))
        torch.testing.assert_close(p.sent[2:, 9], q[2:, 9] + 0.06)
        prev = p.sent.clone()
        p.reset([1, 2], q[1:3])
        self.assertTrue(torch.equal(p.sent[[0, 3]], prev[[0, 3]]))
        self.assertTrue(torch.equal(p.sent[1:3], q[1:3]))
        self.assertTrue(torch.equal(a, q + 4))

    def test_off_and_queue(self):
        q = Q0.repeat(4, 1)
        queue = DelayedTargetQueue(q)
        p = drive(position=False, rate=False, effort=False)
        for i in range(20):
            if i % 4 == 0:
                queue.enqueue(q + i, torch.tensor([0, 1, 3, 5]))
            goal = queue.advance().clone()
            self.assertTrue(torch.equal(goal, p.step(goal, q, q * 0)))

    def test_envelope_not_active_in_policy(self):
        q = Q0.repeat(4, 1)
        old = drive(rate=False, envelope=True, effort=False)
        new = drive(rate=False)
        self.assertAlmostEqual(old.step(q + 1, q, q * 0)[0, 9].item(), 0.85, 6)
        self.assertAlmostEqual(new.step(q + 1, q, q * 0)[0, 9].item(), 1.4, 6)
        new.step(q + 4, q, q * 0)
        self.assertTrue(new.effort_hit.any())
        self.assertFalse(new.pd_fault.any())

    def test_rate_scales_with_dt(self):
        for dt in (0.002, 0.005):
            p = drive(dt=dt)
            q = Q0.repeat(4, 1)
            for _ in range(round(0.02 / dt)):
                p.step(q + 0.4, q, q * 0)
            torch.testing.assert_close(p.sent[:, 9], q[:, 9] + 0.24)
        print("2ms/5ms rad", discretization())

    def test_scalar_replay(self):
        # Independent scalar budget and slew in Python double precision.
        rng = np.random.default_rng(411)
        p = drive()
        ref = Q0.repeat(4, 1).numpy().astype(float)
        for _ in range(32):
            q = Q0 + torch.tensor(rng.normal(0, 0.15, (4, 29)), dtype=torch.float32)
            a = Q0 + torch.tensor(rng.normal(0, 2, (4, 29)), dtype=torch.float32)
            v = torch.tensor(rng.normal(0, 5, (4, 29)), dtype=torch.float32)
            for i in range(4):
                for j, name in enumerate(NAMES):
                    row = DOC["profile"]["joints"][name]
                    lo, hi = row["lo"], row["hi"]
                    goal = min(hi, max(lo, float(a[i, j])))
                    inc = 0.005 * row["rate"]
                    target = min(
                        hi, max(lo, min(ref[i, j] + inc, max(ref[i, j] - inc, goal)))
                    )
                    low, high = [
                        float(q[i, j])
                        + (row["kd"] * float(v[i, j]) + sgn * row["effort"]) / row["kp"]
                        for sgn in (-1, 1)
                    ]
                    low, high = max(lo, low), min(hi, high)
                    ref[i, j] = min(high, max(low, target)) if low <= high else target
            np.testing.assert_allclose(p.step(a, q, v).numpy(), ref, atol=1e-6, rtol=0)

    def test_blocking_and_hard_fault(self):
        p = drive()
        strict = torch.tensor([True, True, True, False])
        guard = Protection(p, strict)
        q = Q0.repeat(4, 1)
        v = q * 0
        v[:, 9] = 11
        up = torch.tensor([1.0, 1.0, 0.50, 1.0])
        trip = guard.feedback(q, v, v * 0, up, torch.zeros(4, 3), 1)[0]
        self.assertEqual(trip.tolist(), [True, True, False, False])
        self.assertEqual(guard.hard.tolist(), [False, False, True, False])
        for tick in (4, 104):
            guard.reply(
                p.hi.expand_as(q), strict, tick, torch.tensor([True, False, True, True])
            )
        self.assertEqual(guard.blocked.tolist(), [True, False, False, False])
        self.assertFalse(
            guard.feedback(q, v * 0, v * 0, torch.ones(4), torch.zeros(4, 3), 105)[
                0
            ].any()
        )
        self.assertTrue(torch.equal(guard.latched, trip))

    def test_protection(self):
        p = drive()
        guard = Protection(p, torch.tensor([False, True, True, True]))
        q = Q0.repeat(4, 1)
        v = q * 0
        v[:, 9] = torch.tensor([11, 10, 10.1, 0])
        q[3, 1] = p.lo[1] - 0.011
        args = q, v, v * 0, torch.ones(4), torch.zeros(4, 3)
        self.assertEqual(
            guard.feedback(*args, 1)[0].tolist(), [False, False, True, True]
        )
        guard.feedback(*args, 101)
        self.assertTrue(torch.equal(guard.latched, guard.blocked))
        self.assertEqual(v[0, 9], 11)


if __name__ == "__main__":
    unittest.main()
