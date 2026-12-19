"""Single-policy G1 rig simulation. Only an in-memory C++ pipe, no DDS/ROS nodes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .control import to_sdk
from .fetch_g1 import DEFAULT_DIR
from .g1 import BUNDLE, DT, Inference, Q0, SDK_NAMES, State, WYS_FROM_SDK, rotation
from .joystick import DEADBAND, MAX_FORWARD_SPEED, MAX_YAW_RATE
from .rig import (
    FIELDS,
    WARMUP,
    Responder,
    RigVelocity,
    profile,
    template,
    unique_fields,
)
from .rig_trace import DRIVE, POLICY
from .sim2sim import Camera, scene
from .velocity import features

DRIVER = Path("outputs/rig/stepjepa_sim_drive")
SERVO = 0.002
STRIDE = round(DT / SERVO)


@dataclass(frozen=True)
class Case:
    name: str
    # Each row is a segment duration, forward velocity, and yaw rate.
    segments: tuple
    terrain: str = "flat"
    depth_ms: int = 0
    odom_ms: int = 0
    imu_ms: int = 0
    reply_ms: int = 0
    jitter_ms: int = 0
    friction: float | None = None
    load_kg: float = 0
    push_n: float = 0
    velocity: str = "origin"
    nominal_pd: bool = False
    depth_std_m: float = 0
    odom_std_mps: float = 0
    gyro_std_rps: float = 0
    attitude_std_deg: float = 0
    motor_ms: int = 0
    filter_tau_ms: float = 0
    capture_estimator: bool = False

    def __post_init__(self):
        if self.terrain not in {
            "flat",
            "stairs",
            "down",
            "stones",
        } or self.velocity not in {"com", "origin", "gru"}:
            raise ValueError("Unknown terrain or velocity reference")
        for v in (
            self.depth_ms,
            self.imu_ms,
            self.odom_ms,
            self.motor_ms,
            self.reply_ms,
            self.jitter_ms,
        ):
            if not isinstance(v, int) or v < 0 or v % 2:
                raise ValueError("Delays must use nonnegative 2 ms increments")
        if (
            self.depth_ms % 20
            or self.reply_ms < self.jitter_ms
            or self.reply_ms + self.jitter_ms >= 20
        ):
            raise ValueError("Use whole depth frames and 0 <= reply lag < 20 ms")
        if any(
            not np.isfinite(v) or v < 0
            for v in (
                self.depth_std_m,
                self.odom_std_mps,
                self.gyro_std_rps,
                self.attitude_std_deg,
            )
        ):
            raise ValueError("Invalid sensor noise")
        if not np.isfinite(self.filter_tau_ms) or self.filter_tau_ms < 0:
            raise ValueError("Invalid velocity filter time constant")
        if self.velocity == "gru" and (
            self.odom_std_mps or self.odom_ms or self.filter_tau_ms
        ):
            raise ValueError("GRU does not consume odometry")


def walk(name, speed=0.30, seconds=2.4, **kw):
    return Case(name, ((2, 0, 0), (seconds, speed, 0), (1.6, 0, 0)), **kw)


CASES = {
    s.name: s
    for s in (
        Case("stand", ((60, 0, 0),)),
        Case("quiet", ((6, 0, 0),)),
        *(walk(f"walk{v}", v / 100) for v in [10, 15, 18, 20, 22, 24, 26, 28, 30]),
        walk("long18", 0.18, seconds=8),
        Case("release20", ((2, 0, 0), (2.4, 0.20, 0), (5, 0, 0))),
        Case("restart", ((2, 0, 0), (2, 0.30, 0), (2, 0, 0), (2, 0.30, 0), (2, 0, 0))),
        Case("turn", ((2, 0, 0), (2, 0, 0.5), (2, 0, -0.5), (2, 0, 0))),
        Case("curve", ((2, 0, 0), (2, 0.30, 0.4), (2, 0.30, -0.4), (2, 0, 0))),
        walk("stairs", seconds=13, terrain="stairs"),
        walk("stones", seconds=13, terrain="stones"),
        walk("depth", depth_ms=40),
        walk("odom", odom_ms=40),
        walk("imu", imu_ms=10),
        walk("reply", reply_ms=8),
        walk("jitter", reply_ms=8, jitter_ms=6),
        walk("load", load_kg=1),
        walk("friction", friction=0.55),
        walk("push", push_n=30),
        walk("com", velocity="com"),
        walk("gru", velocity="gru"),
    )
}


def stick(x):
    if abs(x) > 1:
        raise ValueError("Requested velocity exceeds the rig command range")
    return np.sign(x) * (DEADBAND + (1 - DEADBAND) * abs(x)) if x else 0.0


def command(case, step):
    end = 0
    for duration, v, w in case.segments:
        end += round(duration / SERVO)
        if step < end:
            return v, w
    raise IndexError(step)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bundle(root=BUNDLE):
    info = json.loads((root / "manifest.json").read_text())
    required = {"actor.ts", "foothold_predictor.ts", "bev_sru.ts", "bev_sru_cuda.ts"}
    if not required.issubset(info["weights"]):
        raise ValueError("Incomplete bundle manifest")
    for name, spec in info["weights"].items():
        if checksum(root / name) != spec["sha256"]:
            raise ValueError(f"Bundle mismatch: {name}")
    return info["weights"]["actor.ts"]["sha256"]


def plant(case, profile_file=None, fixture_rate=False):
    m, d, ids, motors = scene(
        DEFAULT_DIR / "g1.xml",
        4 if case.terrain in ("stairs", "down") else 0,
        0.10,
        0.38,
        stones=case.terrain == "stones",
        descending=case.terrain == "down",
    )
    m.opt.timestep = SERVO
    if case.friction is not None:
        m.geom_friction[:, 0] = case.friction
    if case.load_kg:
        m.body_mass[m.body("torso_link").id] += case.load_kg
        mj.mj_setConst(m, d)
        d.qpos[2] = 0.78
        d.qpos[m.jnt_qposadr[ids]] = Q0
        d.ctrl[motors] = Q0
    if profile_file:
        cfg = json.loads(profile_file.read_text(), object_pairs_hook=unique_fields)
    else:
        # Synthetic values from test_rig, exclusively for virtual plant checks.
        cfg = template()
        cfg.update(tilt=0.6, gyro=5, temp=60, settle=0.1)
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
    if case.nominal_pd:
        gains = to_sdk(
            np.column_stack(
                (m.actuator_gainprm[motors, 0], -m.actuator_biasprm[motors, 2])
            )
        )
        for key, (kp, kd) in zip(SDK_NAMES, gains):
            cfg["joints"][key].update(kp=float(kp), kd=float(kd))
    if fixture_rate:
        if not profile_file:
            raise ValueError("Rate comparison needs a source profile")
        for name, joint in cfg["joints"].items():
            if fixture_rate == "all" or fixture_rate in name:
                joint["rate"] = 12
    # A run has its own fixed simulated duration. Never write out this virtual profile.
    cfg.update(unit_id="virtual", machine=5, duration=0)
    wire, limits = profile(cfg, "virtual", allow_policy=True)
    for key, col, sign in [("kp", 1, -1), ("kd", 2, -1)]:
        values = np.array([cfg["joints"][n][key] for n in SDK_NAMES])[WYS_FROM_SDK]
        m.actuator_biasprm[motors, col] = sign * values
        if key == "kp":
            m.actuator_gainprm[motors, 0] = values
    mj.mj_forward(m, d)
    return m, d, ids, motors, wire, limits


class PolicyLog:
    def __init__(self):
        self.rows = []
        self.ns = 0

    def record(self, seq, phase, cmd, state, action, raw, target):
        self.rows.append(
            (
                seq,
                self.ns,
                phase,
                cmd.copy(),
                state.linear.copy(),
                state.angular.copy(),
                to_sdk(action),
                raw,
                target,
            )
        )


def contact(m, d, feet):
    # Actual ground contacts only. Normal load and contact coordinates per foot.
    load = np.zeros(2)
    points = np.full((2, 4, 3), np.nan)
    count = [0, 0]
    force = np.empty(6)
    for index, c in enumerate(d.contact):
        a, b = m.geom_bodyid[c.geom]
        if a and b:
            continue
        foot = feet.get(a + b)
        if foot is None:
            continue
        mj.mj_contactForce(m, d, index, force)
        if force[0] > 1e-4:
            load[foot] += force[0]
            if count[foot] < 4:
                points[foot, count[foot]] = c.pos
                count[foot] += 1
    return load, points


class SimVelocityFilter:
    """Causal one-pole filter at the policy sampling period, reset per episode."""

    def __init__(self, tau_ms):
        self.alpha = -np.expm1(-DT * 1000 / tau_ms) if tau_ms else 1.0
        self.value = None

    def update(self, sample):
        self.value = (
            sample.copy()
            if self.value is None or self.alpha == 1
            else self.value + self.alpha * (sample - self.value)
        )
        return self.value


def rollout(case, directory, device, profile_file=None, fixture_rate=False, seed=72):
    torch.set_num_threads(1)
    actor_hash = verify_bundle()
    m, d, ids, motors, wire, limits = plant(case, profile_file, fixture_rate)
    camera = Camera(m)
    rng = np.random.default_rng(seed)
    depth_rng, odom_rng, imu_rng = [
        np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(3)
    ]
    motor_queue = deque([d.ctrl[motors].copy() for _ in range(case.motor_ms // 2)])
    lever = m.body("pelvis").ipos.copy()
    lpf = SimVelocityFilter(case.filter_tau_ms)
    accelerations = deque(maxlen=1 + case.imu_ms // 2)
    estimator_inputs = []
    policy = Inference(device, 0)
    policy.warmup()
    gru = None
    if case.velocity == "gru":
        gru = RigVelocity(Path(__file__).with_name("velocity.pt"))
        neutral = State(
            rotation([1, 0, 0, 0]), np.zeros(3), np.zeros(3), Q0, np.zeros(29)
        )
        for i in range(-WARMUP, 0):
            gru.step(features(neutral, [0, 0, 9.81]), i * DT)
    images = deque(maxlen=1 + case.depth_ms // 20)
    history = deque(maxlen=1 + max(case.depth_ms, case.odom_ms, case.imu_ms) // 2)
    feet = {
        m.body(f"{side}_ankle_roll_link").id: index
        for index, side in enumerate(("left", "right"))
    }
    trace = PolicyLog()
    agent = Responder(policy, limits, estimator=gru, trace=trace)
    frames = []
    samples = []
    directory.mkdir(parents=True, exist_ok=False)
    total = sum(round(t / SERVO) for t, *_ in case.segments)
    with (
        (directory / "native.log").open("w") as err,
        (directory / "policy.log").open("w") as log,
        redirect_stdout(log),
        subprocess.Popen(
            [DRIVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err
        ) as proc,
    ):

        def send(data):
            proc.stdin.write(data + b"\n")
            proc.stdin.flush()

        send(wire)
        hello = proc.stdout.readline().split()
        if hello[:2] != [b"SIM", str(DRIVE.itemsize).encode()]:
            raise RuntimeError("Virtual driver not ready. Check native.log")
        agent.seq = int(hello[2])
        for i in range(total):
            d.xfrc_applied[camera.torso, 1] = case.push_n if 1100 <= i < 1150 else 0.0
            mj.mj_forward(m, d)
            if not np.isfinite(d.qpos).all() or abs(d.time - i * SERVO) > 1e-6:
                raise RuntimeError("Simulator divergence")
            q = d.qpos[m.jnt_qposadr[ids]]
            dq = d.qvel[m.jnt_dofadr[ids]]
            tau = d.qfrc_actuator[m.jnt_dofadr[ids]]
            base = rotation(d.qpos[3:7])
            lin = base.inv().apply(d.qvel[:3])
            # Sensor perturbations go to the policy only. Native guards still see plant state.
            sensed_base = base
            sensed_w = d.qvel[3:6].copy()
            if case.attitude_std_deg:
                sensed_base = base * Rotation.from_rotvec(
                    imu_rng.normal(0, np.deg2rad(case.attitude_std_deg), 3)
                )
            if case.gyro_std_rps:
                sensed_w += imu_rng.normal(0, case.gyro_std_rps, 3)
            history.append(State(sensed_base, sensed_w, lin, q, dq))
            if gru or case.capture_estimator:
                accelerations.append(
                    d.sensor("imu-pelvis-linear-acceleration").data.copy()
                )
            request = i % STRIDE == 0
            v, w = command(case, i)
            if request:
                depth = camera.capture(m, d)
                if case.depth_std_m:
                    depth = np.where(
                        depth > 0,
                        np.clip(
                            depth + depth_rng.normal(0, case.depth_std_m, depth.shape),
                            0,
                            2.5,
                        ),
                        0,
                    ).astype(depth.dtype)
                images.append(depth)
                lag = case.reply_ms // 2
                if case.jitter_ms:
                    r = case.jitter_ms // 2
                    lag += int(rng.integers(-r, r + 1))
            row = np.r_[
                stick(v / MAX_FORWARD_SPEED),
                stick(-w / MAX_YAW_RATE),
                d.qpos[3:7],
                d.qvel[3:6],
                to_sdk(np.column_stack((q, dq, tau))).flatten(),
            ]
            send((str(lag) + " " + " ".join(map(str, row))).encode())
            if request:
                req = proc.stdout.readline().decode()
                if not req:
                    break
                imu = history[max(0, len(history) - 1 - case.imu_ms // 2)]
                odom = history[max(0, len(history) - 1 - case.odom_ms // 2)]
                state = State(imu.base, imu.angular, odom.linear, q, dq)
                if case.odom_std_mps:
                    state.linear = state.linear + odom_rng.normal(
                        0, case.odom_std_mps, 3
                    )
                if gru or case.capture_estimator:
                    sensor_features = features(state, accelerations[0])
                if case.capture_estimator:
                    estimator_inputs.append(
                        (sensor_features, state.linear, odom.angular)
                    )
                if gru:
                    state.linear = gru.step(sensor_features, i * SERVO)
                else:
                    if case.velocity == "com":
                        # Conversion uses the gyro measurement at the odometry timestamp.
                        state.linear = state.linear + np.cross(odom.angular, lever)
                    state.linear = lpf.update(state.linear)
                exposure = (
                    history[max(0, len(history) - 1 - case.depth_ms // 2)]
                    if case.depth_ms
                    else state
                )
                trace.ns = (i + lag) * 2_000_000
                send(
                    agent.answer(
                        req, (images[0], state, exposure, case.depth_ms * 0.001)
                    )
                )
            buf = proc.stdout.read(DRIVE.itemsize)
            if len(buf) != DRIVE.itemsize:
                break
            frame = np.frombuffer(buf, dtype=DRIVE)[0]
            if frame["sent_ns"] != i * 2_000_000 or frame["phase"] != 3:
                raise RuntimeError("Unexpected simulated drive record")
            frames.append(frame)
            motor_queue.append(frame["target"][WYS_FROM_SDK])
            applied = motor_queue.popleft()
            loads, pts = contact(m, d, feet)
            samples.append(
                (
                    d.qpos.copy(),
                    d.subtree_com[m.body("pelvis").id].copy(),
                    loads,
                    pts,
                    lin,
                    d.qvel[3:6].copy(),
                    (v, w),
                    lag * 2,
                    to_sdk(applied),
                )
            )
            d.ctrl[motors] = applied
            mj.mj_step(m, d)
        proc.stdin.close()
        code = proc.wait(timeout=10)
    messages = (directory / "native.log").read_text().splitlines()
    stop = next((x[5:] for x in messages if x.startswith("STOP ")), None)
    if (
        not frames
        or (code or len(frames) != total)
        and stop not in ("tilt", "gyro", "estimated PD effort", "measured joint limit")
    ):
        raise RuntimeError(f"Unexpected virtual drive exit {code}: {messages[-3:]}")
    drive = np.array(frames, dtype=DRIVE)
    replies = np.array(trace.rows, dtype=POLICY)
    extra = dict(
        zip(
            (
                "qpos",
                "com",
                "load",
                "points",
                "linear",
                "angular",
                "setpoint",
                "reply_ms",
                "applied_target_sdk",
            ),
            map(np.asarray, zip(*samples)),
        )
    )
    if case.capture_estimator:
        feat, origin, omega = map(np.asarray, zip(*estimator_inputs))
        extra.update(
            estimator_features=feat, odom_input=origin, odom_omega=omega, lever=lever
        )
    cfg = dict(
        case=asdict(case),
        device=device,
        seed=seed,
        actor=actor_hash,
        mujoco=mj.__version__,
        profile_hash=checksum(profile_file) if profile_file else "test_fixture",
        fixture_rate=fixture_rate,
    )
    np.savez_compressed(
        directory / "trace.npz",
        drive=drive,
        policy=replies,
        sdk_names=SDK_NAMES,
        config=json.dumps(cfg),
        **extra,
    )
    from .rig_report import summarize

    result = summarize(drive, replies, extra, stop, messages)
    (directory / "result.json").write_text(
        json.dumps(dict(config=cfg, **result), indent=2, allow_nan=False) + "\n"
    )
    return result


def _run_job(job):
    r = rollout(*job)
    return (
        job[0].name,
        r["termination"],
        r["duration_s"],
        r["zero_latch_s"],
        r["mean_forward"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+", choices=tuple(CASES))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--profile", type=Path)
    p.add_argument(
        "--fixture-rate",
        nargs="?",
        const="all",
        choices=("all", "ankle", "waist", "knee", "hip"),
        help="Virtual-only rate factor on an imported profile",
    )
    p.add_argument("--seed", type=int, default=72)
    p.add_argument("--jobs", type=int, default=1, help="CPU simulation workers")
    args = p.parse_args()
    if args.jobs < 1 or (args.device != "cpu" and args.jobs != 1):
        p.error("Use a positive worker count and one worker for GPU runs")
    if len(set(args.cases)) != len(args.cases) or any(
        (args.output / n).exists() for n in args.cases
    ):
        p.error("Choose unique cases and a fresh output location")
    jobs = [
        (
            CASES[n],
            args.output / n,
            args.device,
            args.profile,
            args.fixture_rate,
            args.seed,
        )
        for n in args.cases
    ]
    if args.jobs == 1:
        for job in jobs:
            print(*_run_job(job), flush=True)
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            for row in pool.map(_run_job, jobs):
                print(*row, flush=True)


if __name__ == "__main__":
    main()
