"""Hardware-free checks against the real SDK2 controller and the bundled DR policy."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from deploy.joystick import Sticks
from deploy.rig_sim import (
    BUNDLE,
    CASES,
    DEFAULT_DIR,
    DRIVER,
    Case,
    SimVelocityFilter,
    command,
    rollout,
    stick,
    verify_bundle,
)


class RigSimTests(unittest.TestCase):
    def test_velocity_filter(self):
        first = np.array([1.0, 0.0, -1.0])
        filt = SimVelocityFilter(40)
        np.testing.assert_array_equal(filt.update(first), first)
        for step in range(1, 6):
            np.testing.assert_allclose(
                filt.update(np.zeros(3)), first * np.exp(-step * 0.5)
            )
        direct = SimVelocityFilter(0)
        direct.update(first)
        np.testing.assert_array_equal(direct.update(-first), -first)
        for tau in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Case("bad", ((2, 0, 0),), filter_tau_ms=tau)
        with self.assertRaises(ValueError):
            Case("bad", ((2, 0, 0),), velocity="gru", filter_tau_ms=40)

    def test_paired_velocity_sources(self):
        from deploy.rig_velocity_study import trials

        profile = Path("draft.json")
        jobs = list(trials(profile, Path("study")))
        self.assertEqual(len(jobs), 160)
        self.assertEqual(len({job[1] for job in jobs}), 160)
        for k in range(0, len(jobs), 5):
            group = jobs[k : k + 5]
            self.assertEqual(
                len({(j[0].segments, j[0].name, *j[2:]) for j in group}), 1
            )
            self.assertEqual(
                [(j[0].velocity, j[0].filter_tau_ms) for j in group],
                [("origin", 0), ("origin", 40), ("com", 0), ("com", 40), ("gru", 0)],
            )
            self.assertTrue(all(j[0].capture_estimator for j in group))
            self.assertEqual(group[-1][0].odom_ms, 0)
            self.assertEqual(group[-1][0].odom_std_mps, 0)

    def test_manifest_and_reference(self):
        digest = verify_bundle()
        ref = BUNDLE.parents[1] / "sample" / "summary.json"
        self.assertEqual(json.loads(ref.read_text())["actor_sha256"], digest)

    def test_command_and_time(self):
        for name in ("walk18", "curve", "turn", "restart"):
            case = CASES[name]
            step = 0
            for duration, v, w in case.segments:
                self.assertEqual(command(case, step), (v, w))
                axes = Sticks(0, stick(v / 0.3), stick(-w))
                np.testing.assert_allclose(axes.command(), [v, 0, w], atol=1e-7)
                step += round(duration / 0.002)
                self.assertEqual(command(case, step - 1), (v, w))
            with self.assertRaises(IndexError):
                command(case, step)
        with self.assertRaises(ValueError):
            stick(1.01)

    @unittest.skipUnless(
        DRIVER.exists() and (DEFAULT_DIR / "g1.xml").is_file(),
        "Needs MuJoCo model and offline stepjepa_sim_drive",
    )
    def test_delayed_packets_and_plant(self):
        case = Case(
            "check",
            ((0.3, 0, 0), (0.3, 0.18, 0)),
            depth_ms=40,
            imu_ms=10,
            odom_ms=40,
            reply_ms=8,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run"
            result = rollout(case, path, "cpu")
            self.assertEqual(result["termination"], "duration")
            self.assertIsNone(result["zero_latch_s"])
            with np.load(path / "trace.npz", allow_pickle=False) as data:
                d, p = data["drive"], data["policy"]
                self.assertEqual((len(d), len(p)), (300, 30))
                self.assertEqual(data["points"].shape, (300, 2, 4, 3))
                self.assertTrue((data["load"][100:].mean(axis=0) > 50).all())
                np.testing.assert_array_equal(d["reply_seq"][4::10], p["seq"])
                np.testing.assert_array_equal(d["sent_ns"][4::10], p["answer_ns"])
                np.testing.assert_array_equal(d["requested"][4::10], p["clipped"])
                np.testing.assert_allclose(p["command"][15:, 0], 0.18, atol=1e-6)
                np.testing.assert_allclose(
                    p["linear"][2:], data["linear"][:-20:10], atol=1e-6
                )
                self.assertLessEqual(
                    np.max(abs(np.diff(d["before_effort"], axis=0))), 0.02401
                )
                self.assertTrue(np.isfinite(data["com"]).all())
                self.assertTrue(np.isfinite(p["action"]).all())

    def test_stress_schedule(self):
        from deploy.rig_stress import trials, idle_trials

        jobs = list(trials(Path("old"), Path("out")))
        self.assertEqual(len({row[1] for row in jobs}), 93)
        self.assertEqual(
            len(list(trials(Path("old"), Path("out"), include_slow=True))), 111
        )
        self.assertEqual(len(list(idle_trials(Path("old"), Path("out")))), 26)
        for case, path, device, profile, rate, seed in jobs:
            self.assertEqual(case.nominal_pd, path.parent.name == "aligned")
            self.assertEqual(bool(rate), case.nominal_pd)
            self.assertEqual(profile is None, path.parent.name == "fixture")
            self.assertLessEqual(max(v for _, v, _ in case.segments), 0.30)
        for kw in (
            dict(motor_ms=-2),
            dict(imu_ms=1),
            dict(depth_ms=12),
            dict(jitter_ms=8),
            dict(reply_ms=14, jitter_ms=6),
            dict(gyro_std_rps=float("nan")),
        ):
            with self.assertRaises(ValueError):
                Case("invalid", (), **kw)

    @unittest.skipUnless(
        DRIVER.exists() and (DEFAULT_DIR / "g1.xml").is_file(), "Needs offline driver"
    )
    def test_motor_delay_and_time_matched_com(self):
        from deploy.rig_sim import plant

        case = Case(
            "down",
            ((0.3, 0, 0), (0.3, 0.3, 0)),
            terrain="down",
            velocity="com",
            odom_ms=40,
            motor_ms=6,
        )
        m, d, *_ = plant(case)
        import mujoco as mj

        for x, h in ((0.8, 0), (1.25, -0.1), (1.8, -0.2), (2.1, -0.3), (2.6, -0.4)):
            dist = mj.mj_ray(
                m,
                d,
                np.array([x, 0.0, 2.0]),
                np.array([0.0, 0.0, -1.0]),
                None,
                1,
                -1,
                np.zeros(1, dtype=np.int32),
            )
            self.assertAlmostEqual(2 - dist, h)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "sim"
            rollout(case, dest, "cpu")
            with np.load(dest / "trace.npz") as z:
                est = z["linear"] + np.cross(z["angular"], m.body("pelvis").ipos)
                np.testing.assert_allclose(
                    z["policy"]["linear"][2:], est[:-20:10], atol=1e-6
                )
                np.testing.assert_array_equal(
                    z["drive"]["target"][:-3], z["applied_target_sdk"][3:]
                )

    @unittest.skipUnless(
        DRIVER.exists() and (DEFAULT_DIR / "g1.xml").is_file(), "Needs offline driver"
    )
    def test_reproducible_sensor_noise(self):
        from deploy.rig_stress import MIX

        case = Case("mix", ((0.32, 0, 0),), velocity="com", **MIX)
        traces = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, seed in enumerate((72, 72, 73)):
                dest = Path(tmp) / str(i)
                rollout(case, dest, "cpu", seed=seed)
                with np.load(dest / "trace.npz") as z:
                    traces.append(z["policy"]["action"])
                    self.assertTrue(set(z["reply_ms"]).issubset({4, 6, 8, 10, 12}))
        np.testing.assert_array_equal(traces[0], traces[1])
        self.assertFalse(np.array_equal(traces[0], traces[2]))
