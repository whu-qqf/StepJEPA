"""Offline shared-memory regression. No ROS, DDS, camera or actuator."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from deploy import g1, shared_sensors as ss
from capture import Capture, Samples, Observer, EXPECTED
from check import require


def exercise(policy):
    policy.reset()
    cap = Capture()
    observer = Observer(policy, cap)
    path = ss.create_shared_file()
    checks = []
    try:
        with ss.SharedSensorsWriter(path) as writer, ss.SharedSensorsReader(path) as reader:
            samples = Samples(reader, None, lambda: None, cap)
            q = np.empty(29, np.float32)
            q[g1.WYS_FROM_SDK] = g1.Q0
            zero = np.zeros(3)
            unit = [1., 0., 0., 0.]

            def inputs(t, tick, speed=0.):
                writer.write_camera(t, "test", depth=np.ones((36, 64), np.float32))
                writer.write_robot(mode_pr=0, n_motor=29, tick=tick, mode_machine=5,
                                   q=q, dq=np.full(29, speed), quat=unit, gyro=zero,
                                   accel=[0., 0., 9.81], has_accel=True, recv=t)
                writer.write_torso_imu(recv=t, quat=unit, gyro=zero)

            def put(t, v, frame="robot_center"):
                writer.write_odom(recv=t-650, host_mono=t, child_frame=frame, linear=v)

            def reject(label, error, message, stationary=False):
                try:
                    samples.aligned(100., stationary, "robot_center")
                except error as exc:
                    require(message in str(exc), "Unexpected error " + str(exc))
                    checks.append(label)
                else:
                    raise RuntimeError("Accepted " + label)

            inputs(100., 1)
            reject("missing", ss.NotReady, "odometry")
            put(99.9, zero)
            reject("stale", ss.NotReady, "odometry")
            put(100., zero, "wrong")
            reject("wrong_frame", ValueError, "twist")
            put(100., zero)
            reject("forced_zero", ValueError, "robot_center", True)
            inputs(100., 2, 0.4)
            reject("moving", RuntimeError, "Motion detected")
            samples.recording = True
            observer.runtime.step = observer.observe_runtime
            for i in range(64):
                t = 101. + i * g1.DT
                inputs(t, 3+i)
                v = np.array([0.18 * np.sin(i/8), 0.01 * np.cos(i/3), -0.003 * i/64])
                put(t, v)
                samples.start = t
                depth, state, exposure, _ = samples.aligned(t, False, "robot_center")
                require(np.array_equal(state.linear, v), "Odometry mismatch")
                observer.step(depth, state, zero, exposure)
            put(t-.1, zero)
            try:
                samples.aligned(t, False, "robot_center")
            except RuntimeError as exc:
                require("odometry" in str(exc), "Expected stale packet during recording")
                checks.append("stale_during_run")
            else:
                raise RuntimeError("Stale odometry reused")
        with TemporaryDirectory() as temp:
            report = cap.report(Path(temp), {}, False)
        for field in ("zero_command", "odom_match", "finite", "raw_history_continuous",
                      "fpm_timing_ok", "raw_q_dq_gyro_ok"):
            require(report[field], field)
        require(cap.n == 64 and report["odom_host_unique"] == 64 and
                report["odom_exact_zero"] == 0 and EXPECTED == 3000, "Unexpected frame count")
        result = dict(ok=True, synthetic_frames=cap.n, rejected=checks)
        print("B_ODOM_PROBE_OK", result, flush=True)
        return result
    finally:
        observer.runtime.step = observer.original
        policy.reset()
        Path(path).unlink(missing_ok=True)
