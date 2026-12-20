"""Instrumentation for the existing 50 Hz stationary shadow loop."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from deploy import g1, orin_shadow as shadow

clock = time.monotonic
SECONDS = 60
EXPECTED = round(SECONDS / g1.DT)


def percentile(x):
    return dict(
        zip(
            ("min", "p50", "p95", "p99", "max"),
            np.percentile(x, [0, 50, 95, 99, 100]).tolist(),
        )
    )


class Capture:
    def __init__(self):
        self.n = self.attempts = self.resets = 0
        self.errors = Counter()
        dims = {
            "q": 29,
            "dq": 29,
            "gyro": 3,
            "linear": 3,
            "action": 29,
            "pelvis_wxyz": 4,
            "torso_wxyz": 4,
            "torso_gyro": 3,
            "exposure_q": 29,
            "exposure_wxyz": 4,
            "actor_raw": 299,
            "fpm_used": 70,
        }
        self.rows = {
            k: np.empty((EXPECTED + 2, n), np.float32) for k, n in dims.items()
        }
        self.rows["depth_m"] = np.empty((EXPECTED + 2, 36, 64), np.float32)
        for k in (
            "loop_s",
            "aligned_s",
            "robot_s",
            "pose_s",
            "torso_s",
            "depth_s",
            "infer_s",
            "end_s",
        ):
            self.rows[k] = np.empty(EXPECTED + 2, np.float64)
        for arr in self.rows.values():
            arr.fill(0)

    def report(self, root, meta, complete):
        n = self.n
        a = {k: v[:n] for k, v in self.rows.items()}
        summary = dict(
            meta,
            frames=n,
            attempts=self.attempts,
            resets=self.resets,
            sync_failures=sum(self.errors.values()),
            errors=dict(self.errors.most_common(5)),
            seconds_requested=SECONDS,
            stationary=True,
            velocity_source="forced_zero",
            odometry_tested=False,
            camera_extrinsics="nominal",
            complete=complete,
            shadow_pass=False,
        )
        if n:
            with (root / "frames.npz").open("xb") as f:
                np.savez(f, **a, Q0=g1.Q0, names=np.array(g1.NAMES))
            finite = all(np.isfinite(x).all() for x in a.values())
            obs = a["actor_raw"]
            fp = a["fpm_used"]
            nominal = np.concatenate(
                (obs[:, :9], obs[:, 96:99], a["q"] - g1.Q0, a["dq"]), axis=1
            )
            summary.update(
                finite=finite,
                command_and_velocity_zero=all(
                    not np.any(x)
                    for x in (a["linear"], obs[:, :3], obs[:, 96:99], fp[:, :3])
                ),
                raw_q_dq_gyro_ok=all(
                    np.array_equal(obs[:, i:j], a[k])
                    for i, j, k in ((3, 6, "gyro"), (9, 38, "q"), (38, 67, "dq"))
                ),
                raw_history_continuous=bool(
                    not np.any(obs[0, 67:96])
                    and np.array_equal(obs[1:, 67:96], a["action"][:-1])
                ),
                fpm_timing_ok=bool(
                    np.array_equal(fp[0], nominal[0])
                    and np.array_equal(fp[1:], nominal[:-1])
                ),
                torso_unique=int(np.unique(a["torso_s"]).size),
                depth_unique=int(np.unique(a["depth_s"]).size),
            )
            if finite and n > 1:
                t = a["loop_s"]
                dt = np.diff(t) * 1000
                dur = (a["end_s"] - a["infer_s"]) * 1000
                total = (a["end_s"] - t) * 1000
                summary.update(
                    observed_hz=(n - 1) / float(t[-1] - t[0]),
                    interval_ms=percentile(dt),
                    inference_ms=percentile(dur),
                    loop_to_infer_end_ms=percentile(total),
                    interval_gt35=int((dt > 35).sum()),
                    inference_gt20=int((dur > 20).sum()),
                    loop_to_end_gt20=int((total > 20).sum()),
                    depth_pose_abs_ms=percentile(
                        np.abs(a["pose_s"] - a["depth_s"]) * 1000
                    ),
                )
                for k in ("depth", "torso", "robot"):
                    summary[k + "_age_ms"] = percentile(
                        (a["aligned_s"] - a[k + "_s"]) * 1000
                    )
                raw = np.rad2deg(g1.Q0 + 0.25 * a["action"])
                for name in (
                    "left_ankle_pitch",
                    "right_ankle_pitch",
                    "left_knee",
                    "right_knee",
                    "waist_pitch",
                    "waist_roll",
                ):
                    v = raw[:, g1.NAMES.index(name + "_joint")]
                    summary[name + "_virtual_deg"] = dict(
                        mean=float(v.mean()),
                        std=float(v.std()),
                        min=float(v.min()),
                        max=float(v.max()),
                    )
                summary["shadow_pass"] = (
                    complete
                    and n == self.attempts == EXPECTED
                    and self.resets == 0
                    and not self.errors
                    and summary["interval_gt35"] == 0
                    and all(
                        summary[k]
                        for k in (
                            "command_and_velocity_zero",
                            "raw_q_dq_gyro_ok",
                            "raw_history_continuous",
                            "fpm_timing_ok",
                        )
                    )
                )
        return summary


class Samples(shadow.SharedSamples):
    """Retain the actual slots selected by the upstream alignment check."""

    def __init__(self, reader, bridge, guard, capture):
        super().__init__(reader, bridge, expected_machine=5)
        self.guard = guard
        self.next_check = 0.0
        self.capture = capture
        self.recording = False

    def check(self):
        self.start = clock()
        super().check()
        if self.start >= self.next_check:
            self.guard()
            self.next_check = self.start + 0.25

    def _state(self, slot, linear, torso=None):
        if torso is None:
            raise shadow.NotReady("Missing torso IMU")
        self.slots.append((slot.recv, torso.recv))
        return super()._state(slot, linear, torso)

    def aligned(self, now, stationary, pelvis_frame, estimator=None):
        if not stationary or estimator is not None:
            raise ValueError("Stationary only")
        cap = self.capture
        if self.recording:
            cap.attempts += 1
        self.slots = []
        try:
            values = super().aligned(now, stationary, pelvis_frame, estimator)
        except shadow.NotReady as exc:
            if self.recording:
                cap.errors[str(exc)] += 1
            if "Motion detected" in str(exc):
                raise RuntimeError(str(exc)) from exc
            raise
        if self.recording:
            a, n = cap.rows, cap.n
            a["loop_s"][n], a["aligned_s"][n] = self.start, now
            a["robot_s"][n], a["torso_s"][n] = self.slots[0]
            a["pose_s"][n], a["depth_s"][n] = self.slots[1][0], now - values[3]
        return values

    def wait_for_inputs(self):
        deadline = clock() + 15
        while True:
            self.check()
            try:
                self.aligned(clock(), True, "pelvis")
            except shadow.NotReady:
                if clock() >= deadline:
                    raise
                time.sleep(0.02)
            else:
                self.recording = True
                return


def wxyz(rotation):
    return rotation.as_quat()[[3, 0, 1, 2]]


class Observer:
    """Delegate action history and all computations to the original inference path."""

    def __init__(self, policy, capture):
        self.policy = policy
        self.capture = capture
        self.runtime = policy.runtime
        self.original = self.runtime.step

    def observe_runtime(self, *args):
        previous = self.runtime._previous_fpm_state
        self.fpm = args[2] if previous is None else previous
        result = self.original(*args)
        self.inputs = result["actor_observation"]
        return result

    def reset(self):
        self.capture.resets += 1
        self.policy.reset()

    def step(self, metres, state, command, exposure):
        start = clock()
        out = self.policy.step(metres, state, command, exposure)
        end = clock()
        a, n = self.capture.rows, self.capture.n
        a["infer_s"][n], a["end_s"][n] = start, end
        if out["action"].shape != (29,) or not np.isfinite(out["action"]).all():
            raise ValueError("Invalid actor output")
        a["actor_raw"][n] = self.inputs.numpy()
        a["fpm_used"][n] = self.fpm
        a["depth_m"][n] = metres
        a["linear"][n], a["gyro"][n] = state.linear, state.angular
        a["q"][n], a["dq"][n] = state.q, state.dq
        a["action"][n] = out["action"]
        a["torso_gyro"][n] = state.torso_angular
        a["pelvis_wxyz"][n], a["torso_wxyz"][n] = (
            wxyz(state.base),
            wxyz(state.torso_base),
        )
        a["exposure_wxyz"][n], a["exposure_q"][n] = wxyz(exposure.base), exposure.q
        self.capture.n += 1
        return out


def stream(policy, samples):
    samples.wait_for_inputs()
    observer = Observer(policy, samples.capture)
    observer.runtime.step = observer.observe_runtime
    args = SimpleNamespace(
        stationary=True, seconds=SECONDS, pelvis_frame="pelvis", command=[0.0, 0.0, 0.0]
    )
    try:
        shadow.stream(args, None, samples, observer, None, None)
    finally:
        observer.runtime.step = observer.original


def run(root, meta, policy, graph):
    from check import save

    capture = Capture()
    complete = False
    try:
        bridge = shadow.start_sensor_bridge(
            depth_topic="/camera/camera/depth/image_rect_raw",
            info_topic="/camera/camera/depth/camera_info",
            sdk2_interface="enP8p1s0",
            sdk2_binary=shadow.READER,
            lowstate_topic="/lowstate",
            imu_topic="/secondary_imu",
            odom_topic="",
            joystick_topic="",
        )
        try:
            with shadow.SharedSensorsReader(bridge.path) as reader, graph() as guard:
                stream(policy, Samples(reader, bridge, guard, capture))
                guard()
        finally:
            bridge.close()
        if Path(bridge.path).exists() or any(
            p.poll() is None for p in bridge.processes.values()
        ):
            raise RuntimeError("Sensor bridge cleanup incomplete")
        complete = True
    finally:
        summary = capture.report(root, meta, complete)
        save(root / "summary.json", summary)
        print("WYS_SUMMARY", summary, flush=True)
    if not summary["shadow_pass"]:
        raise RuntimeError("Stationary regression did not pass. Inspect summary.json.")
