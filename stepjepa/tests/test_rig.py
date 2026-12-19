"""Supported-rig protocol in memory only. Never launches the SDK2 publisher."""

import json
import os
import tempfile
from types import SimpleNamespace as NS
from zipfile import ZipFile
from importlib.util import find_spec
from pathlib import Path
import subprocess
import unittest

import numpy as np
import torch

from deploy.g1 import K64, Q0, Inference, State, rotation, WYS_FROM_SDK
from deploy.control import to_sdk
from deploy.rig_trace import DRIVE, RigTrace
from deploy.rig import (
    FIELDS,
    STAND_SETTLE,
    WARMUP,
    Responder,
    RigVelocity,
    fresh_observation,
    parse_args,
    template,
    profile,
    unique_fields,
)
from deploy.velocity import features
from deploy.orin_shadow import NotReady, Samples
from deploy.sdk2_state import decode_record
from deploy.fetch_g1 import DEFAULT_DIR
from deploy.stand import BUNDLE, DEFAULT as STAND_DEFAULT, HASHES, verified_weights

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(os.environ.get("STEPJEPA_TEST_DRIVER", ROOT / "outputs/rig/stepjepa_drive_test"))
WEIGHTS = ROOT / "deploy/velocity.pt"


def rest_history(est, gravity=9.81):
    rest = State(rotation([1, 0, 0, 0]), np.zeros(3), None, Q0, np.zeros(29))
    x = features(rest, [0, 0, gravity])
    for i in range(WARMUP):
        est.step(x, (i - WARMUP) * 0.02)
    return x


def rig_samples():
    samples = Samples()
    p = np.eye(3, 4)
    p[:, :3] = K64
    p[:2, 2] -= 0.5
    samples.calibrate(NS(p=p.ravel(), width=64, height=36, header=NS(frame_id="depth")))
    return samples


def observe_gru(samples, estimator, depth, t, row, acceleration):
    # Same SJ2 fields, joint reordering and optical-depth processing as the rig.
    fields = " ".join(map(str, np.r_[row, acceleration]))
    _, low = decode_record(f"SJ2 {round(t * 1e9)} {round(t * 500)} 5 {fields}")
    image = NS(
        width=64,
        height=36,
        step=256,
        header=NS(frame_id="depth"),
        data=depth.tobytes(),
        encoding="32FC1",
        is_bigendian=False,
    )
    samples.append(samples.images, t, image)
    samples.append(samples.joints, t, low)
    return samples.aligned(t, False, None, estimator)


def fixture():
    data = template()
    data.update(
        unit_id="virtual", machine=5, tilt=0.6, gyro=5, temp=60, settle=0.1, duration=12
    )
    for joint in data["joints"].values():
        joint.update(zip(FIELDS, [-3, 3, 20, 1, 5, 0.3, 10, 60]))
    return data


class RigTests(unittest.TestCase):
    def test_pure_stand_skips_stepjepa(self):
        from unittest.mock import Mock
        from deploy.stand import DEFAULT, Handoff

        stand = Mock()
        stand.target.return_value = Q0.copy()
        handoff = Handoff(stand)
        np.testing.assert_array_equal(handoff.previous, DEFAULT)
        model = Mock()
        state = State(rotation([1, 0, 0, 0]), np.zeros(3), np.zeros(3), Q0, np.zeros(29))
        sample = (np.zeros((18, 32), dtype=np.float32), state, 0.0, 0)
        np.testing.assert_allclose(
            handoff.target(model, sample, (0, 0, 0), walk=False), Q0
        )
        model.propose.assert_not_called()

        model.propose.return_value = {"action": np.zeros(29, dtype=np.float32)}
        handoff.target(model, sample, (0, 0, 0), walk=True)
        model.reset.assert_called_once()
        model.propose.assert_called_once()
        self.assertAlmostEqual(handoff.weight, 0.125)

    def test_fresh_observation_retry(self):
        attempts = []

        def flaky():
            attempts.append(None)
            if len(attempts) < 3:
                raise NotReady("stream age")
            return 42

        self.assertEqual(fresh_observation(flaky), 42)
        self.assertEqual(len(attempts), 3)

        def stale():
            raise NotReady("still stale")

        with self.assertRaisesRegex(NotReady, "still stale"):
            fresh_observation(stale, timeout=0)

    def test_velocity_selection(self):
        from contextlib import redirect_stderr
        from io import StringIO

        args = [
            "supported-rig",
            "--interface",
            "mock",
            "--unit-id",
            "virtual",
            "--profile",
            "unused",
            "--head",
            "unused",
            "--confirm-supported-and-exclusive",
        ]
        self.assertEqual(parse_args(args).odom, "/odom")
        self.assertEqual(parse_args(args).pelvis_frame, "pelvis")
        self.assertIsNone(parse_args(args).velocity_model)
        self.assertFalse(parse_args(args).zero_only)
        self.assertTrue(parse_args(args + ["--allow-policy", "--zero-only"]).zero_only)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(args + ["--allow-policy", "--zero-only", "--bundled-stand"])
        gru = args + ["--velocity-model", str(WEIGHTS)]
        self.assertIsNone(parse_args(gru).odom)
        for flag in ("--odom", "--pelvis-frame"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(gru + [flag, "custom"])
        with self.assertRaisesRegex(ValueError, "bundled"):
            RigVelocity(Path(__file__))

    def test_velocity_guards(self):
        torch.set_num_threads(1)
        est = RigVelocity(WEIGHTS)
        x = rest_history(est)
        est.reset()
        v = est.step(x, 1)
        for t in (1, 0.98, 1.005, 1.04):
            with self.assertRaises(NotReady):
                est.step(x, t)
        self.assertEqual(est.frames, 1)
        obs = (None, State(None, None, v, None, None), None, 0)
        from unittest.mock import Mock

        m = Mock()
        with self.assertRaisesRegex(ValueError, "GRU history"):
            Responder(m, None, estimator=RigVelocity(WEIGHTS)).answer(
                "REQ 1 3 0 0 0", obs
            )
        m.propose.assert_not_called()

    def test_rolling_velocity_gate(self):
        from unittest.mock import Mock

        torch.set_num_threads(1)
        est = RigVelocity(WEIGHTS)
        good = rest_history(est)
        bad = good.copy()
        bad[8] = 1.0
        handoff = Mock(weight=0.0)
        handoff.target.return_value = Q0
        agent = Responder(Mock(), np.tile([-3., 3.], (29, 1)), handoff, est)
        obs = (None, State(None, None, np.zeros(3), None, None), None, 0)
        response = lambda: agent.answer(
            f"REQ {agent.seq + 1} 4 0 0 0", obs
        )

        self.assertTrue(response().startswith(b"OK "))
        for i in range(STAND_SETTLE + WARMUP):
            est.step(bad, i * 0.02)
        self.assertTrue(response().startswith(b"OK "))
        self.assertGreater(est.stand_metrics["residual_median"], 1.0)
        for _ in range(100):
            est.step(good, est.last + 0.02)
        self.assertTrue(response().startswith(b"READY "))
        for _ in range(WARMUP):
            est.step(bad, est.last + 0.02)
        self.assertTrue(response().startswith(b"OK "))
        self.assertEqual(len(est._stand_samples), WARMUP)

        # StepJEPA-only standing does not wait for the Hiking stand gate.
        single = RigVelocity(WEIGHTS)
        single_agent = Responder(
            Mock(), np.tile([-3., 3.], (29, 1)), None, single
        )
        self.assertTrue(
            single_agent.answer("REQ 1 2 0 0 0", obs).startswith(b"OK ")
        )
        self.assertIsNone(single.stand_skip)

    def test_profile(self):
        with self.assertRaises(ValueError):
            profile(template(), "virtual")
        with self.assertRaises(ValueError):
            profile(fixture(), "wrong-unit")
        with self.assertRaises(ValueError):
            json.loads('{"kd": 1, "kd": 2}', object_pairs_hook=unique_fields)
        data = fixture()
        data["joints"]["left_knee_joint"]["hi"] = 0.1
        with self.assertRaises(ValueError):
            profile(data, "virtual")
        data = fixture()
        data["joints"]["right_knee_joint"]["kd"] = float("nan")
        with self.assertRaises(ValueError):
            profile(data, "virtual")
        unlimited = fixture()
        unlimited["duration"] = 0
        wire, _ = profile(unlimited, "virtual", allow_policy=True, with_stand=True)
        self.assertTrue(wire.startswith(b"G1PR2 5 2 0.6 5 60 0.1 0 "))
        tokens = wire.split()
        nominal = np.array([float(tokens[8 + 9*i + 8]) for i in range(29)])
        np.testing.assert_allclose(nominal, to_sdk(STAND_DEFAULT), atol=1e-6)
        for duration in (-1, 1, 4.9, 60.1):
            data = fixture()
            data["duration"] = duration
            with self.assertRaisesRegex(ValueError, "duration"):
                profile(data, "virtual")

    def test_stand_archive(self):
        graphs = verified_weights()
        self.assertEqual(set(graphs), set(HASHES))
        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder) / "exported"
            export.mkdir()
            broken = Path(folder) / "bad.zip"
            with ZipFile(broken, "w") as z:
                for name, graph in graphs.items():
                    (export / name).write_bytes(graph)
                    z.writestr(f"stand_onboard/exported/{name}", graph[:-1])
            self.assertEqual(verified_weights(folder), graphs)
            with self.assertRaisesRegex(ValueError, "Unexpected stand_onboard"):
                verified_weights(broken)

    def test_stand_mapping(self):
        from deploy.stand import (
            INDEX,
            SIGN,
            DEFAULT,
            SCALE,
            encode_action,
            decode_action,
        )

        with self.assertRaises(ValueError):
            profile(fixture(), "virtual", with_stand=True)
        sdk = WYS_FROM_SDK[INDEX]
        np.testing.assert_array_equal(
            sdk,
            [
                15,
                22,
                14,
                16,
                23,
                13,
                17,
                24,
                12,
                18,
                25,
                0,
                6,
                19,
                26,
                1,
                7,
                20,
                27,
                2,
                8,
                21,
                28,
                3,
                9,
                4,
                10,
                5,
                11,
            ],
        )
        np.testing.assert_array_equal(SIGN, np.where((sdk >= 12) & (sdk <= 14), -1, 1))
        np.testing.assert_allclose(
            to_sdk(DEFAULT)[:6], [-0.312, 0, 0, 0.669, -0.363, 0]
        )
        np.testing.assert_allclose(
            SCALE[[0, 2, 11, 17, 23]],
            [0.43857731, 0.43857731, 0.54754647, 0.07450087, 0.35066147],
        )
        action = np.linspace(-0.7, 0.7, 29, dtype=np.float32)
        np.testing.assert_allclose(
            encode_action(decode_action(action)), action, atol=1e-6
        )

    def test_supervisor_protocol(self):
        class Model:
            def reset(self):
                self.previous = None

            def propose(self, depth, state, command, exposure):
                self.command = command
                return {"action": np.arange(29, dtype=np.float32)}

            def commit(self, action):
                self.previous = action

        model = Model()
        limits = profile(fixture(), "virtual")[1]
        r = Responder(model, limits)
        obs = (None, State(None, None, np.zeros(3), None, None), None, 0)
        for i in range(3):
            self.assertEqual(
                r.answer(f"REQ {i + 1} {i} 0 0 0", obs), (b"OK 1", b"OK 2", b"OK 3")[i]
            )
            self.assertIsNone(model.previous)
        values = r.answer("REQ 4 3 0 .64 0", obs).split()
        np.testing.assert_allclose(model.command, (0.18, 0, 0))
        expected = to_sdk(Q0 + 0.25 * np.arange(29))
        np.testing.assert_allclose(
            np.array(values[2:], float), np.clip(expected, -3, 3)
        )
        np.testing.assert_array_equal(model.previous, np.arange(29))
        with self.assertRaises(ValueError):
            r.answer("REQ 4 3 0 0 0", obs)
        with self.assertRaises(ValueError):
            r.answer("REQ 5 2 0 0 0", obs)

    def test_zero_only(self):
        from unittest.mock import Mock

        model = Mock()
        model.propose.return_value = {"action": np.zeros(29)}
        responder = Responder(model, profile(fixture(), "virtual")[1], zero_only=True)
        state = State(None, None, np.array([.1, .2, .3]), Q0, np.zeros(29))
        sample = (None, state, None, 0)
        responder.answer("REQ 1 2 0 0 0", sample)
        responder.answer("REQ 2 3 -1 1 1", sample)
        np.testing.assert_array_equal(model.propose.call_args.args[2], np.zeros(3))
        np.testing.assert_array_equal(state.linear, [.1, .2, .3])
        with self.assertRaises(ValueError):
            responder.answer("REQ 3 3 0 2 0", sample)

    def test_waist_trace(self):
        from unittest.mock import Mock

        model = Mock()
        action = np.arange(29, dtype=np.float32)
        model.propose.return_value = {"action": action}
        limits = profile(fixture(), "virtual")[1]
        state = State(None, np.zeros(3), np.array([0.1, 0., 0.]), Q0, np.zeros(29))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.npz"
            with RigTrace(path) as trace:
                responder = Responder(model, limits, trace=trace)
                responder.answer("REQ 1 2 0 0 0", (None, state, None, 0))
                responder.answer("REQ 2 3 0 0 0", (None, state, None, 0))
                self.assertEqual(DRIVE.itemsize, 1312)
                frames = np.zeros(3, dtype=DRIVE)
                frames["sent_ns"] = [30, 0, 20]
                frames["phase"] = 3
                frames["reply_seq"] = 2
                frames["tau_est"][0, 13] = -1.5
                os.pwrite(trace.buffer.fileno(), frames.tobytes(), 0)
            with np.load(path) as result:
                np.testing.assert_array_equal(result["drive"]["sent_ns"], [20, 30])
                self.assertEqual(result["drive"]["tau_est"][-1, 13], -1.5)
                self.assertTrue(np.isnan(result["policy"]["action"][0]).all())
                np.testing.assert_equal(result["policy"]["action"][1, 12:15], [2, 5, 8])
                np.testing.assert_allclose(result["policy"]["raw"][1], to_sdk(Q0 + .25 * action))
                np.testing.assert_allclose(result["policy"]["linear"][1], state.linear)
            with self.assertRaises(FileExistsError), RigTrace(path):
                self.fail("trace overwrite")

    @unittest.skipUnless(DRIVER.exists(), "Build STEPJEPA_MOTION tests")
    def test_native_interlocks(self):
        wire, _ = profile(fixture(), "virtual")
        r = subprocess.run([DRIVER], input=wire, capture_output=True, timeout=5)
        self.assertEqual(r.returncode, 0, r.stderr)
        enabled, _ = profile(fixture(), "virtual", allow_policy=True)
        r = subprocess.run([DRIVER], input=enabled, capture_output=True, timeout=5)
        self.assertEqual(r.returncode, 0, r.stderr)
        dual, _ = profile(fixture(), "virtual", allow_policy=True, with_stand=True)
        r = subprocess.run([DRIVER], input=dual, capture_output=True, timeout=5)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run([DRIVER], input=b"G1PR1 5", capture_output=True, timeout=5)
        self.assertNotEqual(r.returncode, 0)

    @unittest.skipUnless(
        DRIVER.exists() and (DEFAULT_DIR / "g1.xml").exists(),
        "Needs native test and MuJoCo model",
    )
    def test_mujoco_policy_packets(self):
        self._rollout()

    @unittest.skipUnless(
        DRIVER.exists()
        and (DEFAULT_DIR / "g1.xml").exists()
        and find_spec("onnxruntime") is not None,
        "Needs native test, MuJoCo and onnxruntime",
    )
    def test_stand_walk_stand(self):
        from deploy.stand import Stand, Handoff

        handoff = Handoff(Stand(os.environ.get("STEPJEPA_STAND_DIR", BUNDLE)))
        for stop in (250, 258, 266):
            with self.subTest(stop=stop):
                self._rollout(handoff, stop)

    @unittest.skipUnless(
        DRIVER.exists()
        and (DEFAULT_DIR / "g1.xml").exists()
        and find_spec("onnxruntime") is not None,
        "Needs native test, MuJoCo and onnxruntime",
    )
    def test_gru_policy_and_handoff(self):
        from deploy.stand import Stand, Handoff

        for handoff in (None, Handoff(Stand())):
            with self.subTest(dual=handoff is not None):
                self._rollout(handoff, stop=258, estimator=RigVelocity(WEIGHTS))

    @unittest.skipUnless(
        DRIVER.exists() and (DEFAULT_DIR / "g1.xml").exists()
        and find_spec("onnxruntime") is not None,
        "Needs native test, MuJoCo and onnxruntime",
    )
    def test_gru_walk_stand_walk(self):
        from deploy.stand import Stand, Handoff

        self._rollout(Handoff(Stand()), stop=258, estimator=RigVelocity(WEIGHTS), retry=True)

    def _rollout(self, handoff=None, stop=250, estimator=None, retry=False):
        import mujoco as mj
        from deploy.stand import torso_imu
        from deploy.sim2sim import Camera, scene

        torch.set_num_threads(1)
        m, d, ids, motors = scene(DEFAULT_DIR / "g1.xml", 0, 0.15, 0.4)
        if handoff is not None:
            foot = m.body("left_ankle_roll_link").id
            initial_height = d.xpos[foot, 2]
            d.qpos[m.jnt_qposadr[ids]] = STAND_DEFAULT
            d.ctrl[motors] = STAND_DEFAULT
            mj.mj_forward(m, d)
            d.qpos[2] += initial_height - d.xpos[foot, 2]
            mj.mj_forward(m, d)
        camera = Camera(m)
        cfg = fixture()
        # Virtual test values only. Never export to a rig profile.
        rows = to_sdk(
            np.column_stack(
                (
                    m.jnt_range[ids],
                    m.actuator_gainprm[motors, 0],
                    -m.actuator_biasprm[motors, 2],
                )
            )
        )
        for j, row in zip(cfg["joints"].values(), rows):
            j.update(zip(FIELDS, [*row.tolist(), 12, 0.95, 45, 145]))
        wire, limits = profile(
            cfg, "virtual", allow_policy=True, with_stand=handoff is not None
        )
        agent = Responder(Inference("cpu", 0), limits, handoff, estimator)
        if estimator is not None:
            from deploy.velocity_sim import com_velocity

            samples = rig_samples()
            rest_history(estimator)
            errors = []
        tilt, projected, violations = [], 0, 0
        effort = m.actuator_forcerange[motors, 1]
        kp = m.actuator_gainprm[motors, 0]
        kd = -m.actuator_biasprm[motors, 2]
        speeds, xs = [], []
        raw_projected = 0
        m.opt.timestep = 0.002
        last = to_sdk(d.ctrl[motors])
        with subprocess.Popen(
            [DRIVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc:
            proc.stdin.write(wire + b"\n")
            for i in range(4000):
                mj.mj_forward(m, d)
                q = d.qpos[m.jnt_qposadr[ids]]
                dq = d.qvel[m.jnt_dofadr[ids]]
                tau = d.qfrc_actuator[m.jnt_dofadr[ids]]
                row = np.r_[
                    d.qpos[3:7],
                    d.qvel[3:6],
                    to_sdk(np.column_stack((q, dq, tau))).flatten(),
                ]
                if handoff and i % 10 == 0:
                    k = i // 10
                    # L1 held. X to walk, A to stop, including one deflected-stick return.
                    # At k=333 the return has lasted 1.5 s, but the velocity
                    # window after the 28-step handoff is still incomplete.
                    press_x = k == 75 or (retry and k in (333, 380))
                    keys = 2 | (1024 if press_x else (256 if k == stop else 0))
                    ly = 0.64 if 100 <= k < stop or (stop == 258 and k == stop) else 0.0
                    row_string = f"{keys} {ly} " + " ".join(map(str, row))
                else:
                    row_string = " ".join(map(str, row))
                proc.stdin.write((row_string + "\n").encode())
                proc.stdin.flush()
                if i % 10 == 0:
                    req = proc.stdout.readline().decode()
                    self.assertTrue(req.startswith("REQ "), req)
                    if i == 0:
                        agent.seq = (
                            int(req.split()[1]) - 1
                        )  # virtual alignment already completed
                    base = rotation(d.qpos[3:7])
                    state = State(
                        base, d.qvel[3:6], base.inv().apply(d.qvel[:3]), q, dq
                    )
                    depth = camera.capture(m, d)
                    if estimator is None:
                        sample = (depth, state, state, 0)
                    else:
                        acc = d.sensor("imu-pelvis-linear-acceleration").data
                        sample = observe_gru(
                            samples, estimator, depth, d.time, row, acc
                        )
                        errors.append(abs(sample[1].linear - com_velocity(m, d, base)))
                    if handoff:
                        vel = np.empty(6)
                        mj.mj_objectVelocity(
                            m, d, mj.mjtObj.mjOBJ_XBODY, m.body("torso_link").id, vel, 1
                        )
                        self.assertLess(
                            np.max(abs(torso_imu(state)[0] - vel[:3])), 1e-8
                        )
                        self.assertEqual(
                            int(req.split()[2]), 3 if 75 < k < stop or (retry and k > 380) else 4
                        )
                        tilt.append(np.degrees(np.arccos(base.as_matrix()[2, 2])))
                        speeds.append(np.linalg.norm(d.qvel[:2]))
                        xs.append(d.qpos[0])
                    reply = agent.answer(req, sample)
                    if retry and k in (333, 380):
                        self.assertEqual(reply.split()[0], b"OK" if k == 333 else b"READY")
                    if estimator is not None and (
                        handoff is None or int(req.split()[2]) == 3
                    ):
                        runtime = agent.model.runtime
                        np.testing.assert_array_equal(
                            runtime._state[-1][:3], sample[1].linear
                        )
                        np.testing.assert_array_equal(
                            runtime._previous_fpm_state[:3], sample[1].linear
                        )
                    proc.stdin.write(reply + b"\n")
                    proc.stdin.flush()
                target = np.fromstring(proc.stdout.readline(), sep=" ")
                self.assertEqual(
                    target.size, 29, (i, d.time, d.qpos[:3], agent.clipped)
                )
                self.assertLessEqual(np.max(abs(target - last)), 0.024001)
                self.assertTrue(
                    np.all(
                        (target >= limits[:, 0] - 1e-6)
                        & (target <= limits[:, 1] + 1e-6)
                    )
                )
                d.ctrl[motors] = target[WYS_FROM_SDK]
                # Same-state counterfactual, no edits to plant or sender gains.
                if handoff:
                    raw_projected += int(
                        np.count_nonzero(
                            abs(kp * (handoff.previous - q) - kd * dq) > effort + 1e-6
                        )
                    )
                    projected_q = np.clip(
                        d.ctrl[motors],
                        q + (kd * dq - effort) / kp,
                        q + (kd * dq + effort) / kp,
                    )
                    projected += int(
                        np.count_nonzero(abs(projected_q - d.ctrl[motors]) > 1e-6)
                    )
                    violations += int(
                        np.count_nonzero(
                            abs(kp * (projected_q - q) - kd * dq) > effort + 1e-6
                        )
                    )
                mj.mj_step(m, d)
                last = target
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=5), 0)
        self.assertTrue(np.isfinite(d.qpos).all())
        if estimator is not None:
            self.assertEqual(estimator.frames, WARMUP + 400)
            self.assertLess(np.max(np.mean(errors, axis=0)), 0.05)
            print("GRU COM velocity MAE (m/s)", np.mean(errors, axis=0))
        # Teleoperation now clamps forward speed to 0.30 m/s; the native
        # controller also slew-limits targets.  Keep this assertion focused on
        # sustained forward progress rather than the previous higher-speed run.
        self.assertGreater(d.qpos[0], .2 if handoff else .5)
        if handoff:
            print(
                f"stop={stop / 50}s peak_tilt={max(tilt):.2f} final_speed={np.mean(speeds[-25:]):.4f} stop_dx={max(xs[stop:]) - xs[stop]:.3f} raw_over={raw_projected} projection_changes={projected}"
            )
            self.assertEqual(violations, 0)
            self.assertLess(max(tilt), 25)
            if retry:
                self.assertEqual(handoff.weight, 1)
            else:
                self.assertLess(np.mean(speeds[-25:]), 0.05)
                self.assertEqual(handoff.weight, 0)
        self.assertGreater(d.qpos[2], 0.6)
        print(
            f"MuJoCo simulated {d.time:.3f}s, x={d.qpos[0]:.3f} m, pelvis z={d.qpos[2]:.3f} m, clipped={agent.clipped}"
        )
