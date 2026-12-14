"""Supported-rig protocol in memory only. Never launches the SDK2 publisher."""

import json
import os
import tempfile
from zipfile import ZipFile
from importlib.util import find_spec
from pathlib import Path
import subprocess
import unittest

import numpy as np
import torch

from deploy.g1 import Q0, Inference, State, rotation, WYS_FROM_SDK
from deploy.control import to_sdk
from deploy.rig import FIELDS, Responder, template, profile, unique_fields
from deploy.fetch_g1 import DEFAULT_DIR
from deploy.stand import BUNDLE, HASHES, verified_weights

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "outputs/rig/stepjepa_drive_test"


def fixture():
    data = template()
    data.update(
        unit_id="virtual", machine=5, tilt=0.6, gyro=5, temp=60, settle=0.1, duration=12
    )
    for joint in data["joints"].values():
        joint.update(zip(FIELDS, [-3, 3, 20, 1, 5, 0.3, 10, 60]))
    return data


class RigTests(unittest.TestCase):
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
                r.answer(f"REQ {i + 1} {i} 0 0 0", obs), f"OK {i + 1}".encode()
            )
            self.assertIsNone(model.previous)
        values = r.answer("REQ 4 3 0 .64 0", obs).split()
        np.testing.assert_allclose(model.command, (0.6, 0, 0))
        expected = to_sdk(Q0 + 0.25 * np.arange(29))
        np.testing.assert_allclose(
            np.array(values[2:], float), np.clip(expected, -3, 3)
        )
        np.testing.assert_array_equal(model.previous, np.arange(29))
        with self.assertRaises(ValueError):
            r.answer("REQ 4 3 0 0 0", obs)
        with self.assertRaises(ValueError):
            r.answer("REQ 5 2 0 0 0", obs)

    @unittest.skipUnless(DRIVER.exists(), "Build STEPJEPA_MOTION tests")
    def test_native_interlocks(self):
        wire, _ = profile(fixture(), "virtual")
        r = subprocess.run([DRIVER], input=wire, capture_output=True, timeout=5)
        self.assertEqual(r.returncode, 0, r.stderr)
        enabled, _ = profile(fixture(), "virtual", allow_policy=True)
        r = subprocess.run([DRIVER], input=enabled, capture_output=True, timeout=5)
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

    def _rollout(self, handoff=None, stop=250):
        import mujoco as mj
        from deploy.stand import torso_imu
        from deploy.sim2sim import Camera, scene

        torch.set_num_threads(1)
        m, d, ids, motors = scene(DEFAULT_DIR / "g1.xml", 0, 0.15, 0.4)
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
        agent = Responder(Inference("cpu", 0), limits, handoff)
        tilt, projected, violations = [], 0, 0
        effort = m.actuator_forcerange[motors, 1]
        kp = m.actuator_gainprm[motors, 0]
        kd = -m.actuator_biasprm[motors, 2]
        speeds, xs = [], []
        raw_projected = 0
        m.opt.timestep = 0.002
        last = to_sdk(Q0)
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
                    keys = 2 | (1024 if k == 75 else (256 if k == stop else 0))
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
                    if handoff:
                        vel = np.empty(6)
                        mj.mj_objectVelocity(
                            m, d, mj.mjtObj.mjOBJ_XBODY, m.body("torso_link").id, vel, 1
                        )
                        self.assertLess(
                            np.max(abs(torso_imu(state)[0] - vel[:3])), 1e-8
                        )
                        self.assertEqual(
                            int(req.split()[2]), 3 if 75 <= k < stop else 4
                        )
                        tilt.append(np.degrees(np.arccos(base.as_matrix()[2, 2])))
                        speeds.append(np.linalg.norm(d.qvel[:2]))
                        xs.append(d.qpos[0])
                    reply = agent.answer(req, (camera.capture(m, d), state, state, 0))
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
        self.assertGreater(d.qpos[0], 1 if handoff else 2)
        if handoff:
            print(
                f"stop={stop / 50}s peak_tilt={max(tilt):.2f} final_speed={np.mean(speeds[-25:]):.4f} stop_dx={max(xs[stop:]) - xs[stop]:.3f} raw_over={raw_projected} projection_changes={projected}"
            )
            self.assertEqual(violations, 0)
            self.assertLess(max(tilt), 25)
            self.assertLess(np.mean(speeds[-25:]), 0.05)
            self.assertEqual(handoff.weight, 0)
        self.assertGreater(d.qpos[2], 0.6)
        print(
            f"MuJoCo simulated {d.time:.3f}s, x={d.qpos[0]:.3f} m, pelvis z={d.qpos[2]:.3f} m, clipped={agent.clipped}"
        )
