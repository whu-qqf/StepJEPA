"""Deterministic G1 simulation checks. No DDS, ROS, device, or model download."""

from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from deploy.control import ControlFault, MockBus, Phase, SimControl, Target, to_sdk
from deploy.g1 import DT, Inference, Q0, SDK_NAMES, State, WYS_FROM_SDK, rotation

NOMINAL = to_sdk(Q0)
RANGES = np.tile([-1.0, 1.0], (29, 1))
DEPTH = np.ones((36, 64))


def active():
    policy = Mock()
    policy.propose.return_value = {"action": np.zeros(29)}
    controller = SimControl(policy, RANGES)
    controller.align(NOMINAL, 0)
    controller.start(NOMINAL)
    return controller


def tick(c, t=0.0, **kwargs):
    inputs = dict(depth=DEPTH, state=None, command=[0.6, 0, 0], state_t=t, depth_t=t, command_t=t)
    return c.step(t, **{**inputs, **kwargs})


class ControlTests(unittest.TestCase):
    def test_joint_impulses(self):
        # Independent training order, to catch an internally consistent but wrong permutation.
        wys = [
            "left_hip_pitch",
            "right_hip_pitch",
            "waist_yaw",
            "left_hip_roll",
            "right_hip_roll",
            "waist_roll",
            "left_hip_yaw",
            "right_hip_yaw",
            "waist_pitch",
            "left_knee",
            "right_knee",
            "left_shoulder_pitch",
            "right_shoulder_pitch",
            "left_ankle_pitch",
            "right_ankle_pitch",
            "left_shoulder_roll",
            "right_shoulder_roll",
            "left_ankle_roll",
            "right_ankle_roll",
            "left_shoulder_yaw",
            "right_shoulder_yaw",
            "left_elbow",
            "right_elbow",
            "left_wrist_roll",
            "right_wrist_roll",
            "left_wrist_pitch",
            "right_wrist_pitch",
            "left_wrist_yaw",
            "right_wrist_yaw",
        ]
        for name, a in zip(wys, np.eye(29)):
            mapped = to_sdk(a)
            self.assertEqual(mapped[SDK_NAMES.index(name + "_joint")], 1.0)
            np.testing.assert_array_equal(mapped[WYS_FROM_SDK], a)

    def test_align_stop_and_close(self):
        c = SimControl(Mock(), RANGES)
        initial = NOMINAL.copy()
        initial[3] += 0.2
        c.align(initial, 4)
        samples = []
        for i in range(4):
            c.align_tick(i * DT)
            samples.append(c.read(i * DT)[3])
        self.assertTrue(np.all(np.diff(samples) < 0))
        self.assertAlmostEqual(samples[-1], NOMINAL[3])
        c.start(NOMINAL)
        c.policy.propose.return_value = {"action": np.zeros(29)}
        tick(c, 4 * DT)
        c.stop()
        frame = tick(c, 5 * DT)
        np.testing.assert_array_equal(frame["command"], np.zeros(3))
        c.close()
        self.assertIsNone(c.bus.latest)
        self.assertEqual(c.transitions, ["passive", "align", "ready", "policy", "stopping", "closed"])

    def test_invalid_handoff(self):
        for c in (SimControl(Mock(), RANGES), active()):
            with self.assertRaises(ControlFault):
                c.start(NOMINAL)
        c = SimControl(Mock(), RANGES)
        c.align(NOMINAL, 0)
        with self.assertRaises(ControlFault):
            c.start(NOMINAL + 0.3)

    def test_watchdog_latches(self):
        c = active()
        tick(c)
        for i in range(4):
            np.testing.assert_array_equal(c.read(i * 0.005), NOMINAL)
        with self.assertRaisesRegex(ControlFault, "watchdog"):
            c.read(2 * DT)
        with self.assertRaisesRegex(ControlFault, "watchdog"):
            tick(c, 3 * DT)
        self.assertEqual(c.phase, Phase.FAULT)
        self.assertIsNone(c.bus.latest)
        self.assertEqual(c.bus.writes, 1)
        self.assertEqual(c.policy.reset.call_count, 2)

    def test_packet_integrity(self):
        bus = MockBus()
        q = NOMINAL.copy()
        bus.send(Target(0, 0, q), 0)
        q[:] = 0
        np.testing.assert_array_equal(bus.read(0), NOMINAL)
        for packet in [
            Target(0, DT, q),
            Target(1, 0, q),
            Target(1, 2 * DT, q),
            Target(1, DT, np.full(29, np.nan)),
            Target(1, DT, q[:-1]),
        ]:
            with self.assertRaises(ControlFault):
                bus.send(packet, DT)
        self.assertEqual(bus.writes, 1)

    def test_bad_inputs(self):
        for bad in (
            dict(enabled=False),
            dict(state_t=-0.05),
            dict(depth_t=-0.16),
            dict(command_t=-0.21),
            dict(depth_t=0.01),
            dict(state_t=np.nan),
            dict(command=[1.01, 0, 0]),
            dict(command=[0, np.nan, 0]),
            dict(depth=np.zeros_like(DEPTH)),
        ):
            c = active()
            with self.subTest(inputs=bad.keys()), self.assertRaises(ControlFault):
                tick(c, **bad)
            c.policy.propose.assert_not_called()
            self.assertEqual(c.phase, Phase.FAULT)
            self.assertIsNone(c.bus.latest)

    def test_invalid_outputs_are_never_committed(self):
        for a in (np.full(29, np.inf), np.zeros(30), np.full(29, np.nan)):
            c = active()
            c.policy.propose.return_value = {"action": a}
            with self.assertRaises(ControlFault):
                tick(c)
            c.policy.commit.assert_not_called()
            self.assertIsNone(c.bus.latest)
        c = active()
        tick(c)
        with self.assertRaises(ControlFault):
            tick(c, 0.0)  # replay the timestamp after inference
        c.policy.commit.assert_called_once()
        self.assertIsNone(c.bus.latest)

    def test_previous_action_and_limits(self):
        c = active()
        a = np.zeros(29)
        a[13] = 7
        c.policy.propose.return_value = {"action": a}
        result = tick(c)
        self.assertEqual(result["outside_sdk"].sum(), 1)
        self.assertAlmostEqual(c.read(0)[4], 1.0)
        c.policy.commit.assert_called_once_with(a)
        self.assertAlmostEqual(result["target_raw_sdk"][4], Q0[13] + 1.75)

    def test_reference_trace_with_real_policy(self):
        torch.set_num_threads(1)
        policy = Inference("cpu", 1)
        c = SimControl(policy, RANGES, limited=False)
        c.align(NOMINAL, 0)
        c.start(NOMINAL)
        path = Path(__file__).resolve().parents[2] / "deploy/sample/rollout.npz"
        with np.load(path, allow_pickle=False) as saved:
            data = dict(saved)
        for i in range(10):
            state = State(
                rotation(data["qpos"][i, 3:7]), *[data[k][i] for k in ("angular", "linear", "q", "dq")]
            )
            out = tick(c, i * DT, depth=data["metres"][i], state=state)
            np.testing.assert_allclose(out["action"], data["action"][i], atol=0.005)
            np.testing.assert_array_equal(c.read(i * DT)[WYS_FROM_SDK], Q0 + 0.25 * out["action"])
        with self.assertRaises(ControlFault):
            tick(c, 10 * DT, command_t=-1)
        np.testing.assert_array_equal(policy.previous, np.zeros(29))
        self.assertEqual(policy.runtime._age, 0)


class MuJoCoControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util

        from deploy.fetch_g1 import DEFAULT_DIR

        cls.xml = DEFAULT_DIR / "g1.xml"
        if not cls.xml.is_file() or importlib.util.find_spec("mujoco") is None:
            raise unittest.SkipTest("Optional MuJoCo model or module absent")

    def test_bounded_correction_and_reset(self):
        from deploy.sim2sim import scene
        from deploy.sim_drive import SimDrive

        m, d, _, _ = scene(self.xml, 0, 0.1, 0.38)
        ids = np.array([m.joint(n).id for n in SDK_NAMES])
        motors = np.array([m.actuator(n).id for n in SDK_NAMES])
        drive = SimDrive(m, ids, motors, "compensated")
        ankle = SDK_NAMES.index("left_ankle_pitch_joint")
        self.assertAlmostEqual(drive.kp[ankle], 28.5012462, places=6)
        self.assertAlmostEqual(drive.kd[ankle], 1.81444569, places=6)
        np.testing.assert_array_equal(drive.limits[ankle], [-50, 50])
        raw = NOMINAL.astype(float)
        raw[ankle] = 3.4499445
        d.qpos[drive.q[ankle]] = -0.4816985072523918
        d.qvel[drive.v[ankle]] = -2.8359889132449005
        drive.prepare(raw)
        with self.assertRaisesRegex(ValueError, "disagree"):
            drive.step(d, raw)
        reading = drive.step(d, drive.bounded)
        self.assertAlmostEqual(d.ctrl[motors[ankle]], 0.5236)
        self.assertAlmostEqual(reading["tau_raw_pd"][ankle], 117.20247, places=4)
        self.assertAlmostEqual(reading["tau_limited"][ankle], 33.79801, places=4)
        self.assertEqual(reading["tau_applied"][ankle], 50.0)
        # The bias itself is capped. Do not promise equivalence under arbitrary velocity.
        d.qpos[drive.q[ankle]] = 0.50
        d.qvel[drive.v[ankle]] = 10.0
        for sign in (1.0, -1.0):
            raw[ankle] = 4.0 * sign
            drive.prepare(raw)
            self.assertEqual(drive.offset[ankle], sign * 50)
            reading = drive.step(d, drive.bounded)
            if sign == 1.0:
                self.assertLess(reading["tau_applied"][ankle], reading["tau_reference"][ankle])
            self.assertLessEqual(abs(reading["tau_applied"][ankle]), 50)
        drive.prepare(NOMINAL)
        np.testing.assert_array_equal(m.actuator_biasprm[motors, 0], np.zeros(29))
        reading = drive.step(d, NOMINAL)
        np.testing.assert_allclose(reading["tau_applied"], reading["tau_reference"], atol=1e-8)

    def test_actual_closed_loop(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        from deploy.sim2sim import run

        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                xml=self.xml,
                stairs=4,
                rise=0.15,
                tread=0.38,
                seconds=0.8,
                device="cpu",
                delay=1,
                targets="reference",
                viewer=False,
                remote_demo=False,
                align_seconds=0,
                command=[0.6, 0.0, 0.0],
                output=Path(tmp),
            )
            with redirect_stdout(StringIO()):
                self.assertEqual(run(args), "duration")
            sample = Path(__file__).resolve().parents[2] / "deploy/sample/rollout.npz"
            with np.load(sample) as ref, np.load(args.output / "rollout.npz") as actual:
                self.assertEqual(len(actual["t"]), 40)
                np.testing.assert_allclose(actual["qpos"], ref["qpos"][:40], atol=1e-4)
                np.testing.assert_array_equal(
                    actual["target_sdk"][:, WYS_FROM_SDK], Q0 + 0.25 * actual["action"]
                )
                np.testing.assert_allclose(actual["tau_applied"], actual["tau_reference"], atol=1e-8)
                np.testing.assert_allclose(actual["drive_q_sdk"][:, 0, WYS_FROM_SDK], actual["q"])
                np.testing.assert_allclose(actual["drive_dq_sdk"][:, 0, WYS_FROM_SDK], actual["dq"])
                baseline = actual["xyz"]
            args.targets = "compensated"
            with redirect_stdout(StringIO()):
                self.assertEqual(run(args), "duration")
            with np.load(args.output / "rollout.npz") as actual:
                self.assertTrue(actual["outside_sdk"].any())
                self.assertTrue(np.any(actual["bias_nm_sdk"] != 0))
                np.testing.assert_allclose(actual["tau_applied"], actual["tau_compensated"], atol=1e-8)
                np.testing.assert_allclose(actual["xyz"], baseline, atol=1e-5)
