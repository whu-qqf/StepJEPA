"""Cross-process sensor transport for live StepJEPA shadow inference.

The camera and robot bridges run in separate processes so high-rate ROS 2
callbacks never compete with CUDA inference for the Python GIL. Shared memory
is a 1 MiB file in /dev/shm with byte-range locks for each region.
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import mmap
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from .errors import NotReady

_trace = None
SHM_SIZE = 1 << 20
CLOCK_LEAD_TOLERANCE = 0.020
TORSO_IMU_MAX_AGE = 0.050
LOCK_CAMERA = 0
LOCK_ROBOT = 1
LOCK_ODOM = 2
LOCK_JOYSTICK = 3
LOCK_TORSO = 4

CAM_OFFSET = 4096
CAM_HDR_DTYPE = np.dtype(
    [
        ("stamp", "<f8"),
        ("recv", "<f8"),
        ("error_kind", "<i4"),
        ("error_code", "<i4"),
        ("frame_id", "S32"),
        ("error_msg", "S128"),
        ("pad", "u1", (72,)),
    ]
)
CAM_DEPTH_OFFSET = CAM_OFFSET + 256
CAM_DEPTH_SHAPE = (36, 64)

ROBOT_OFFSET = 32768
ROBOT_HDR_DTYPE = np.dtype(
    [
        ("write_count", "<u8"),
        ("latest_recv", "<f8"),
        ("error_kind", "<i4"),
        ("error_code", "<i4"),
        ("error_msg", "S128"),
        ("pad", "u1", (104,)),
    ]
)
ROBOT_N_SLOTS = 128
ROBOT_SLOT_DTYPE = np.dtype(
    [
        ("seq", "<u8"),
        ("recv", "<f8"),
        ("mode_pr", "<i4"),
        ("n_motor", "<i4"),
        ("tick", "<u4"),
        ("mode_machine", "<u4"),
        ("has_accel", "<i4"),
        ("q", "<f4", (29,)),
        ("dq", "<f4", (29,)),
        ("quat", "<f4", (4,)),
        ("gyro", "<f4", (3,)),
        ("accel", "<f4", (3,)),
        ("pad", "u1", (76,)),
    ]
)
ROBOT_SLOTS_OFFSET = ROBOT_OFFSET + 256

ODOM_OFFSET = 131072
ODOM_DTYPE = np.dtype(
    [
        ("write_count", "<u8"),
        ("recv", "<f8"),
        ("host_mono", "<f8"),
        ("child_frame", "S32"),
        ("linear", "<f8", (3,)),
        ("pad", "u1", (176,)),
    ]
)

JOY_OFFSET = 163840
JOY_DTYPE = np.dtype(
    [
        ("write_count", "<u8"),
        ("mono", "<f8"),
        ("axes", "<f4", (4,)),
        ("pad", "u1", (224,)),
    ]
)

TORSO_OFFSET = 196608
TORSO_DTYPE = np.dtype(
    [
        ("write_count", "<u8"),
        ("recv", "<f8"),
        ("quat", "<f4", (4,)),
        ("gyro", "<f4", (3,)),
        ("pad", "u1", (212,)),
    ]
)

assert CAM_HDR_DTYPE.itemsize == 256
assert ROBOT_HDR_DTYPE.itemsize == 256
assert ROBOT_SLOT_DTYPE.itemsize == 384
assert ODOM_DTYPE.itemsize == 256
assert JOY_DTYPE.itemsize == 256
assert TORSO_DTYPE.itemsize == 256
assert CAM_DEPTH_OFFSET + 36 * 64 * 4 < ROBOT_OFFSET
assert ROBOT_SLOTS_OFFSET + ROBOT_N_SLOTS * 384 < ODOM_OFFSET
assert ODOM_OFFSET + 256 < JOY_OFFSET
assert JOY_OFFSET + 256 < TORSO_OFFSET
assert TORSO_OFFSET + 256 < SHM_SIZE


def _decode_str(value):
    raw = value.tobytes() if hasattr(value, "tobytes") else bytes(value)
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


class _RegionLock:
    def __init__(self, fd, offset, *, shared):
        self.fd = fd
        self.offset = offset
        self.shared = shared

    def __enter__(self):
        command = fcntl.LOCK_SH if self.shared else fcntl.LOCK_EX
        while True:
            try:
                fcntl.lockf(self.fd, command, 1, self.offset)
                return self
            except InterruptedError:
                continue

    def __exit__(self, exc_type, exc, tb):
        while True:
            try:
                fcntl.lockf(self.fd, fcntl.LOCK_UN, 1, self.offset)
                return
            except InterruptedError:
                continue


class _MappedRegions:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR)
        try:
            self.mm = mmap.mmap(self.fd, SHM_SIZE, access=mmap.ACCESS_WRITE)
        except Exception:
            os.close(self.fd)
            raise
        self.cam_hdr = np.ndarray((1,), dtype=CAM_HDR_DTYPE, buffer=self.mm, offset=CAM_OFFSET)
        self.cam_depth = np.ndarray(
            CAM_DEPTH_SHAPE, dtype="<f4", buffer=self.mm, offset=CAM_DEPTH_OFFSET
        )
        self.robot_hdr = np.ndarray((1,), dtype=ROBOT_HDR_DTYPE, buffer=self.mm, offset=ROBOT_OFFSET)
        self.robot_slots = np.ndarray(
            (ROBOT_N_SLOTS,), dtype=ROBOT_SLOT_DTYPE, buffer=self.mm, offset=ROBOT_SLOTS_OFFSET
        )
        self.odom = np.ndarray((1,), dtype=ODOM_DTYPE, buffer=self.mm, offset=ODOM_OFFSET)
        self.joy = np.ndarray((1,), dtype=JOY_DTYPE, buffer=self.mm, offset=JOY_OFFSET)
        self.torso = np.ndarray((1,), dtype=TORSO_DTYPE, buffer=self.mm, offset=TORSO_OFFSET)

    def close(self):
        for name in ("cam_hdr", "cam_depth", "robot_hdr", "robot_slots", "odom", "joy", "torso"):
            setattr(self, name, None)
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass(frozen=True)
class CameraSample:
    stamp: float
    recv: float
    error_kind: int
    error_code: int
    frame_id: str
    error_msg: str
    depth: np.ndarray | None


@dataclass(frozen=True)
class RobotSlot:
    seq: int
    recv: float
    mode_pr: int
    n_motor: int
    tick: int
    mode_machine: int
    has_accel: bool
    q: np.ndarray
    dq: np.ndarray
    quat: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray


@dataclass(frozen=True)
class RobotSnapshot:
    error_kind: int
    error_code: int
    error_msg: str
    write_count: int
    current: RobotSlot | None
    pose: RobotSlot | None


@dataclass(frozen=True)
class OdomSample:
    recv: float
    host_mono: float
    child_frame: str
    linear: np.ndarray


@dataclass(frozen=True)
class JoystickSample:
    mono: float
    axes: np.ndarray


@dataclass(frozen=True)
class TorsoImuSample:
    recv: float
    quat: np.ndarray
    gyro: np.ndarray


class SharedSensorsWriter(_MappedRegions):
    def write_camera(self, stamp, frame_id, error_kind=0, error_code=0, error_msg="", depth=None):
        if _trace and error_kind:
            _trace["camera_log"].emit(dict(shot=stamp,kind=error_kind,code=error_code,text=error_msg.encode()))
        with _RegionLock(self.fd, LOCK_CAMERA, shared=False):
            self.cam_hdr["stamp"][0] = float(stamp)
            self.cam_hdr["recv"][0] = time.monotonic()
            self.cam_hdr["error_kind"][0] = int(error_kind)
            self.cam_hdr["error_code"][0] = int(error_code)
            self.cam_hdr["frame_id"][0] = str(frame_id).encode("utf-8")[:32]
            self.cam_hdr["error_msg"][0] = str(error_msg).encode("utf-8")[:128]
            if depth is not None:
                self.cam_depth[...] = np.asarray(depth, dtype=np.float32)

    def write_robot(
        self,
        *,
        mode_pr,
        n_motor,
        tick,
        mode_machine,
        q,
        dq,
        quat,
        gyro,
        accel,
        has_accel,
        recv,
    ):
        with _RegionLock(self.fd, LOCK_ROBOT, shared=False):
            n = int(self.robot_hdr["write_count"][0])
            if self.robot_hdr["error_kind"][0] == 2:
                return  # A fatal stream error must remain visible to a slower reader.
            tick = int(tick) & 0xFFFFFFFF
            if n:
                prev = self.robot_slots[(n - 1) % ROBOT_N_SLOTS]
                delta = (tick - int(prev["tick"])) & 0xFFFFFFFF
                if not delta:
                    return  # Do not refresh receipt time or add a duplicate pose.
                if delta >= 0x80000000:
                    raise ValueError(
                        f"LowState tick discontinuity: reverse {prev['tick']} -> {tick}"
                    )
                if mode_machine != prev["mode_machine"]:
                    raise ValueError(
                        "LowState machine discontinuity: "
                        f"{prev['mode_machine']} -> {mode_machine}"
                    )
                prev_recv = float(prev["recv"])
                if recv <= prev_recv:
                    if prev_recv - recv > 0.005:
                        raise ValueError(
                            "LowState receipt time discontinuity: "
                            f"{prev_recv} -> {recv}"
                        )
                    recv = prev_recv + 1e-9
            if not np.isfinite(recv) or mode_pr != 0 or n_motor < 29:
                raise ValueError("Invalid G1-29 LowState header")
            index = n % ROBOT_N_SLOTS
            self.robot_slots["seq"][index] = n + 1
            self.robot_slots["recv"][index] = float(recv)
            self.robot_slots["mode_pr"][index] = int(mode_pr)
            self.robot_slots["n_motor"][index] = int(n_motor)
            self.robot_slots["tick"][index] = int(tick) & 0xFFFFFFFF
            self.robot_slots["mode_machine"][index] = int(mode_machine) & 0xFFFFFFFF
            self.robot_slots["has_accel"][index] = int(bool(has_accel))
            self.robot_slots["q"][index, :] = q
            self.robot_slots["dq"][index, :] = dq
            self.robot_slots["quat"][index, :] = quat
            self.robot_slots["gyro"][index, :] = gyro
            self.robot_slots["accel"][index, :] = accel
            self.robot_hdr["write_count"][0] = n + 1
            self.robot_hdr["latest_recv"][0] = float(recv)
            self.robot_hdr["error_kind"][0] = 0
            self.robot_hdr["error_code"][0] = 0
            self.robot_hdr["error_msg"][0] = b""

    def write_robot_error(self, error_kind, error_code, error_msg):
        with _RegionLock(self.fd, LOCK_ROBOT, shared=False):
            self.robot_hdr["error_kind"][0] = int(error_kind)
            self.robot_hdr["error_code"][0] = int(error_code)
            self.robot_hdr["error_msg"][0] = str(error_msg).encode("utf-8")[:128]

    def write_odom(self, *, recv, host_mono, child_frame, linear):
        with _RegionLock(self.fd, LOCK_ODOM, shared=False):
            n = int(self.odom["write_count"][0])
            self.odom["write_count"][0] = n + 1
            self.odom["recv"][0] = float(recv)
            self.odom["host_mono"][0] = float(host_mono)
            self.odom["child_frame"][0] = str(child_frame).encode("utf-8")[:32]
            self.odom["linear"][0, :] = np.asarray(linear, dtype=np.float64).reshape(3)

    def write_joystick(self, *, mono, axes):
        with _RegionLock(self.fd, LOCK_JOYSTICK, shared=False):
            n = int(self.joy["write_count"][0])
            self.joy["write_count"][0] = n + 1
            self.joy["mono"][0] = float(mono)
            self.joy["axes"][0, :] = np.asarray(axes, dtype=np.float32).reshape(4)

    def write_torso_imu(self, *, recv, quat, gyro):
        q = np.asarray(quat, dtype=np.float32).reshape(4)
        w = np.asarray(gyro, dtype=np.float32).reshape(3)
        t = float(recv)
        if not (
            np.isfinite(q).all()
            and np.isfinite(w).all()
            and np.isfinite(t)
            and abs(np.linalg.norm(q) - 1.0) < 0.02
        ):
            raise ValueError("Invalid torso IMU sample")
        with _RegionLock(self.fd, LOCK_TORSO, shared=False):
            self.torso["write_count"][0] += 1
            self.torso["recv"][0] = t
            self.torso["quat"][0, :] = q
            self.torso["gyro"][0, :] = w


class SharedSensorsReader(_MappedRegions):
    def read_camera(self):
        with _RegionLock(self.fd, LOCK_CAMERA, shared=True):
            error_kind = int(self.cam_hdr["error_kind"][0])
            depth = self.cam_depth.copy() if error_kind == 0 else None
            return CameraSample(
                stamp=float(self.cam_hdr["stamp"][0]),
                recv=float(self.cam_hdr["recv"][0]),
                error_kind=error_kind,
                error_code=int(self.cam_hdr["error_code"][0]),
                frame_id=_decode_str(self.cam_hdr["frame_id"][0]),
                error_msg=_decode_str(self.cam_hdr["error_msg"][0]),
                depth=depth,
            )

    def _robot_slot(self, index):
        return RobotSlot(
            seq=int(self.robot_slots["seq"][index]),
            recv=float(self.robot_slots["recv"][index]),
            mode_pr=int(self.robot_slots["mode_pr"][index]),
            n_motor=int(self.robot_slots["n_motor"][index]),
            tick=int(self.robot_slots["tick"][index]),
            mode_machine=int(self.robot_slots["mode_machine"][index]),
            has_accel=bool(self.robot_slots["has_accel"][index]),
            q=np.array(self.robot_slots["q"][index, :], dtype=np.float32, copy=True),
            dq=np.array(self.robot_slots["dq"][index, :], dtype=np.float32, copy=True),
            quat=np.array(self.robot_slots["quat"][index, :], dtype=np.float32, copy=True),
            gyro=np.array(self.robot_slots["gyro"][index, :], dtype=np.float32, copy=True),
            accel=np.array(self.robot_slots["accel"][index, :], dtype=np.float32, copy=True),
        )

    def read_robot(self, shot):
        with _RegionLock(self.fd, LOCK_ROBOT, shared=True):
            error_kind = int(self.robot_hdr["error_kind"][0])
            error_code = int(self.robot_hdr["error_code"][0])
            error_msg = _decode_str(self.robot_hdr["error_msg"][0])
            n = int(self.robot_hdr["write_count"][0])
            if error_kind:
                return RobotSnapshot(error_kind, error_code, error_msg, n, None, None)
            if n == 0:
                return RobotSnapshot(0, 0, "", 0, None, None)
            seqs = self.robot_slots["seq"]
            recvs = self.robot_slots["recv"]
            valid = np.flatnonzero((seqs > 0) & (seqs <= n) & (seqs > n - ROBOT_N_SLOTS))
            if valid.size == 0:
                return RobotSnapshot(0, 0, "", n, None, None)
            current_index = int(valid[np.argmax(seqs[valid])])
            pose_index = int(valid[np.argmin(np.abs(recvs[valid] - shot))])
            current = self._robot_slot(current_index)
            pose = self._robot_slot(pose_index)
        return RobotSnapshot(0, 0, "", n, current, pose)

    def read_odom(self):
        with _RegionLock(self.fd, LOCK_ODOM, shared=True):
            if int(self.odom["write_count"][0]) == 0:
                return None
            return OdomSample(
                recv=float(self.odom["recv"][0]),
                host_mono=float(self.odom["host_mono"][0]),
                child_frame=_decode_str(self.odom["child_frame"][0]),
                linear=np.array(self.odom["linear"][0, :], dtype=np.float64, copy=True),
            )

    def read_joystick(self):
        with _RegionLock(self.fd, LOCK_JOYSTICK, shared=True):
            if int(self.joy["write_count"][0]) == 0:
                return None
            return JoystickSample(
                mono=float(self.joy["mono"][0]),
                axes=np.array(self.joy["axes"][0, :], dtype=np.float32, copy=True),
            )

    def read_torso_imu(self):
        with _RegionLock(self.fd, LOCK_TORSO, shared=True):
            if int(self.torso["write_count"][0]) == 0:
                return None
            return TorsoImuSample(
                recv=float(self.torso["recv"][0]),
                quat=np.array(self.torso["quat"][0, :], dtype=np.float32, copy=True),
                gyro=np.array(self.torso["gyro"][0, :], dtype=np.float32, copy=True),
            )


class SharedSamples:
    """Samples-compatible reader backed by the cross-process sensor bridge."""

    def __init__(self, reader, bridge=None, *, expected_machine=None):
        from .g1 import State, WYS_FROM_SDK, rotation

        self.reader = reader
        self.bridge = bridge
        self._expected_machine = None if expected_machine is None else int(expected_machine)
        self._State = State
        self._wys = WYS_FROM_SDK
        self._rotation = rotation

    def check(self):
        if self.bridge is not None:
            self.bridge.check()

    def _state(self, slot, linear, torso=None):
        if slot.n_motor < 29 or slot.mode_pr != 0:
            raise ValueError("Expected G1-29 pitch/roll (PR) joint coordinates")
        q = np.asarray(slot.q, dtype=np.float32)[self._wys]
        dq = np.asarray(slot.dq, dtype=np.float32)[self._wys]
        base = self._rotation(slot.quat)
        torso_base = torso_angular = None
        if torso is not None:
            torso_base = self._rotation(torso.quat)
            torso_angular = np.asarray(torso.gyro, dtype=np.float32)
        return self._State(
            base,
            np.asarray(slot.gyro, dtype=np.float32),
            linear,
            q,
            dq,
            torso_base=torso_base,
            torso_angular=torso_angular,
        )

    def aligned(self, now, stationary, pelvis_frame, estimator=None):
        camera = self.reader.read_camera()
        if camera.error_kind == 1:
            raise NotReady(camera.error_msg or "Waiting for depth, CameraInfo and LowState")
        if camera.error_kind == 2:
            raise ValueError(camera.error_msg or "Invalid camera input")
        if camera.depth is None or camera.stamp <= 0:
            raise NotReady("Waiting for depth, CameraInfo and LowState")
        shot = camera.stamp
        robot = self.reader.read_robot(shot)
        if robot.error_kind == 1:
            raise NotReady(robot.error_msg or "Waiting for depth, CameraInfo and LowState")
        if robot.error_kind == 2:
            raise ValueError(robot.error_msg or "Invalid LowState input")
        if robot.current is None or robot.pose is None:
            raise NotReady("Waiting for depth, CameraInfo and LowState")
        current = robot.current
        pose = robot.pose
        if self._expected_machine is not None and (
            current.mode_machine != self._expected_machine or pose.mode_machine != self._expected_machine
        ):
            raise ValueError("Feedback mode_machine differs from profile")
        tick_time = current.recv
        pose_time = pose.recv
        if not (
            -CLOCK_LEAD_TOLERANCE <= now - shot <= 0.080
            and -CLOCK_LEAD_TOLERANCE <= now - tick_time <= 0.020
            and abs(pose_time - shot) <= CLOCK_LEAD_TOLERANCE
        ):
            raise NotReady(
                f"Check clock sync and stream age "
                f"(depth {(now - shot) * 1000:.0f}, joints {(now - tick_time) * 1000:.0f}, "
                f"pose {(pose_time - shot) * 1000:.0f} ms)"
            )
        torso = self.reader.read_torso_imu()
        if torso is not None and not (
            -CLOCK_LEAD_TOLERANCE <= now - torso.recv <= TORSO_IMU_MAX_AGE
        ):
            raise NotReady(
                f"Stale torso IMU ({(now - torso.recv) * 1000:.0f} ms)"
            )
        depth = camera.depth
        if estimator is not None:
            if stationary:
                raise ValueError("Use only one velocity source")
            if not current.has_accel:
                raise ValueError("Missing pelvis accelerometer in LowState")
            if estimator.last == tick_time:
                raise NotReady("Repeated LowState sample")
            from .velocity import features

            state = self._state(current, None, torso)
            state.linear = estimator.step(features(state, current.accel), tick_time)
            return depth, state, self._state(pose, state.linear, torso), now - shot
        if stationary:
            velocity = np.zeros(3)
        else:
            odom = self.reader.read_odom()
            if odom is None or not -CLOCK_LEAD_TOLERANCE <= now - odom.host_mono <= 0.060:
                raise NotReady("Missing or stale pelvis odometry")
            if odom.child_frame != pelvis_frame:
                raise ValueError("Odometry twist must be expressed at the pelvis in pelvis axes")
            velocity = odom.linear
        state = self._state(current, velocity, torso)
        if not stationary and getattr(self, "audit", None) is not None:
            self.audit.selected = self.audit.rings["select"].emit(dict(
                current=current.seq, pose=pose.seq, shot=shot, odom=odom.host_mono,
                torso=torso.recv if torso else -1., linear=velocity, quat=current.quat,
                pose_quat=pose.quat, seq=self.audit.seq))
        if stationary and (np.max(abs(state.dq)) > 0.3 or np.linalg.norm(state.angular) > 0.15):
            raise NotReady("Motion detected during stationary calibration")
        return depth, state, self._state(pose, velocity, torso), now - shot


class SharedSticks:
    """Receiver-compatible joystick reader backed by the sensor bridge."""

    def __init__(self, reader):
        self.reader = reader

    def read(self):
        from .joystick import MAX_AGE, Sticks

        sample = self.reader.read_joystick()
        if sample is None:
            raise ValueError("Waiting for WirelessController")
        if time.monotonic() - sample.mono > MAX_AGE:
            raise ValueError("Stale WirelessController stream")
        sticks = Sticks(float(sample.axes[0]), float(sample.axes[1]), float(sample.axes[2]))
        sticks.command()
        return sticks


def _stop_handler(signum, frame):
    raise KeyboardInterrupt


def camera_bridge_main(path, depth_topic, info_topic):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, Image

    from .vision import read_depth, rectify_grid

    signal.signal(signal.SIGTERM, _stop_handler)
    signal.signal(signal.SIGINT, _stop_handler)
    rclpy.init(args=[])
    writer = SharedSensorsWriter(path)
    node = rclpy.create_node("stepjepa_camera_bridge")
    state = {"info": None, "maps": None, "key": None, "info_error": None}

    def on_info(raw):
        if _trace:
            _trace["camera_cdr"].emit(dict(info=True, size=len(raw), data=raw))
        try:
            msg = deserialize_message(raw, CameraInfo)
        except Exception as exc:
            state["info"] = None
            state["maps"] = None
            state["key"] = None
            state["info_error"] = (2, 5, f"{type(exc).__name__}: {exc}")
            return
        try:
            key = (
                int(msg.width),
                int(msg.height),
                str(msg.header.frame_id),
                *[float(x) for x in msg.p],
            )
            if key != state["key"]:
                state["maps"] = rectify_grid(msg)
                state["key"] = key
            state["info"] = msg
            state["info_error"] = None
        except ValueError as exc:
            state["info"] = None
            state["maps"] = None
            state["key"] = None
            state["info_error"] = (2, 4, str(exc))
        except Exception as exc:
            state["info"] = None
            state["maps"] = None
            state["key"] = None
            state["info_error"] = (2, 5, f"{type(exc).__name__}: {exc}")

    def on_depth(raw):
        # Use the local monotonic receipt time for cross-sensor alignment. The
        # RealSense ROS wrapper anchors hardware-clock frames to a wall-clock
        # base once, so a host clock adjustment can otherwise skew depth
        # against the SDK2 LowState stream.
        shot = time.monotonic()
        if _trace:
            _trace["camera_cdr"].emit(dict(info=False, size=len(raw), data=raw),round(shot*1e9))
        try:
            msg = deserialize_message(raw, Image)
        except Exception as exc:
            writer.write_camera(0.0, "", 2, 5, f"{type(exc).__name__}: {exc}")
            return
        frame_id = str(msg.header.frame_id)
        if state["info_error"] is not None:
            kind, code, text = state["info_error"]
            writer.write_camera(shot, frame_id, kind, code, text)
            return
        if state["info"] is None or state["maps"] is None:
            writer.write_camera(shot, frame_id, 1, 1, "Waiting for depth, CameraInfo and LowState")
            return
        try:
            depth = read_depth(msg, state["info"], state["maps"])
        except NotReady as exc:
            writer.write_camera(shot, frame_id, 1, 2, str(exc))
        except ValueError as exc:
            writer.write_camera(shot, frame_id, 2, 4, str(exc))
        except Exception as exc:
            writer.write_camera(shot, frame_id, 2, 5, f"{type(exc).__name__}: {exc}")
        else:
            writer.write_camera(shot, frame_id, 0, 0, "", depth)
            if _trace:
                stamp = msg.header.stamp
                _trace["camera"].emit(dict(shot=shot, header_ns=stamp.sec*10**9+stamp.nanosec,
                    frame=frame_id.encode(), width=msg.width, height=msg.height, encoding=msg.encoding.encode(),
                    step=msg.step, big=msg.is_bigendian, p=state["info"].p, size=len(msg.data),
                    pixels=bytes(msg.data), valid=True, metres=depth))

    node.create_subscription(
        CameraInfo, info_topic, on_info, qos_profile_sensor_data, raw=True
    )
    node.create_subscription(
        Image, depth_topic, on_depth, qos_profile_sensor_data, raw=True
    )
    try:
        while rclpy.ok():
            try:
                rclpy.spin_once(node, timeout_sec=0.1)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(
                    f"camera bridge message error: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        writer.close()


def robot_bridge_main(
    path,
    lowstate_topic,
    odom_topic="",
    joystick_topic="",
    sdk2_interface="",
    sdk2_binary="",
):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from contextlib import nullcontext
    from .sdk2_state import Reader

    signal.signal(signal.SIGTERM, _stop_handler)
    signal.signal(signal.SIGINT, _stop_handler)
    rclpy.init(args=[])
    writer = SharedSensorsWriter(path)
    node = rclpy.create_node("stepjepa_robot_bridge")
    if node.get_parameter("use_sim_time").value:
        raise ValueError("Expected live system clock")

    def store(msg, recv):
        n_motor = len(msg.motor_state)
        q = np.zeros(29, dtype=np.float32)
        dq = np.zeros(29, dtype=np.float32)
        n_use = min(29, n_motor)
        if n_use:
            motors = msg.motor_state[:n_use]
            q[:n_use] = [float(m.q) for m in motors]
            dq[:n_use] = [float(m.dq) for m in motors]
        imu = msg.imu_state
        writer.write_robot(
            mode_pr=int(msg.mode_pr),
            n_motor=n_motor,
            tick=int(msg.tick),
            mode_machine=int(msg.mode_machine),
            q=q,
            dq=dq,
            quat=np.asarray(imu.quaternion, dtype=np.float32).reshape(4),
            gyro=np.asarray(imu.gyroscope, dtype=np.float32).reshape(3),
            accel=imu.accelerometer if imu.accelerometer is not None else np.zeros(3),
            has_accel=imu.accelerometer is not None,
            recv=recv,
        )

        if _trace:
            _trace["robot"].emit(dict(seq=int(writer.robot_hdr["write_count"][0]),recv=recv,
                sdk_ns=msg.sdk_ns,tick=msg.tick,mode=msg.mode_machine,q=q,dq=dq,
                tau=[m.tau_est for m in motors],quat=imu.quaternion,gyro=imu.gyroscope,
                accel=imu.accelerometer))

    if sdk2_interface:
        # The rig uses the same native HG checks and network interface as the
        # sender. Preserve the native monotonic receipt timestamp across the
        # Python pipe; no wall-clock conversion belongs in the control path.

        def on_sdk2_state(age, msg):
            stamp_ns = time.monotonic_ns() - int(round(age * 1e9))
            store(msg, stamp_ns * 1e-9)

        source = Reader(sdk2_interface, on_sdk2_state, sdk2_binary)
    else:
        from rclpy.serialization import deserialize_message
        from unitree_hg.msg import LowState

        source = nullcontext()
        latest = {"raw": None, "recv": 0.0, "seq": 0, "done": 0}

        def on_lowstate(raw):
            latest["seq"] += 1
            latest["raw"] = raw
            latest["recv"] = time.monotonic()

        node.create_subscription(
            LowState, lowstate_topic, on_lowstate, qos_profile_sensor_data, raw=True
        )

        def flush():
            if latest["seq"] == latest["done"] or latest["raw"] is None:
                return
            raw = latest["raw"]
            recv = latest["recv"]
            latest["done"] = latest["seq"]
            try:
                msg = deserialize_message(raw, LowState)
                store(msg, recv)
            except Exception as exc:
                writer.write_robot_error(2, 5, f"{type(exc).__name__}: {exc}")

        node.create_timer(0.005, flush)

    if odom_topic:
        from nav_msgs.msg import Odometry

        def on_odom(msg):
            v = msg.twist.twist.linear
            host = time.monotonic()
            writer.write_odom(
                recv=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                host_mono=host,
                child_frame=str(msg.child_frame_id),
                linear=(float(v.x), float(v.y), float(v.z)),
            )

            if _trace:
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                w, stamp = msg.twist.twist.angular, msg.header.stamp
                _trace["odom"].emit(dict(host=host, header_ns=stamp.sec*10**9+stamp.nanosec,
                    parent=msg.header.frame_id.encode(), child=msg.child_frame_id.encode(),
                    pose=(p.x,p.y,p.z,q.x,q.y,q.z,q.w),pose_cov=msg.pose.covariance,
                    linear=(v.x,v.y,v.z),angular=(w.x,w.y,w.z),twist_cov=msg.twist.covariance),round(host*1e9))
                _trace["bridge"].emit(dict(host=host,seq=writer.odom["write_count"][0],
                                             linear=writer.odom["linear"][0]))

        node.create_subscription(Odometry, odom_topic, on_odom, qos_profile_sensor_data)

    if joystick_topic:
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from unitree_go.msg import WirelessController

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

        def on_joystick(msg):
            writer.write_joystick(
                mono=time.monotonic(),
                axes=(float(msg.lx), float(msg.ly), float(msg.rx), float(msg.ry)),
            )

        node.create_subscription(WirelessController, joystick_topic, on_joystick, qos)

    try:
        with source as reader:
            if reader is not None:
                node.create_timer(0.01, reader.check)
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        writer.close()


def torso_bridge_main(path, imu_topic):
    """Drain the 1 kHz torso IMU into a 50 Hz shared-memory latest-value slot."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from unitree_hg.msg import IMUState

    signal.signal(signal.SIGTERM, _stop_handler)
    signal.signal(signal.SIGINT, _stop_handler)
    rclpy.init(args=[])
    writer = SharedSensorsWriter(path)
    node = rclpy.create_node("stepjepa_torso_bridge")
    latest = {"raw": None, "recv": 0.0, "seq": 0, "done": 0}

    def on_imu(raw):
        latest["seq"] += 1
        latest["raw"] = raw
        latest["recv"] = time.monotonic()
        if _trace:
            _trace["torso_raw"].emit(dict(recv=latest["recv"],size=len(raw),data=raw))

    def flush():
        if latest["seq"] == latest["done"] or latest["raw"] is None:
            return
        raw, recv = latest["raw"], latest["recv"]
        latest["done"] = latest["seq"]
        try:
            msg = deserialize_message(raw, IMUState)
            writer.write_torso_imu(
                recv=recv,
                quat=np.asarray(msg.quaternion, dtype=np.float32).reshape(4),
                gyro=np.asarray(msg.gyroscope, dtype=np.float32).reshape(3),
            )
            if _trace:
                _trace["torso"].emit(dict(recv=recv,quat=msg.quaternion,gyro=msg.gyroscope,
                                           accel=msg.accelerometer))
        except Exception:
            return

    node.create_subscription(
        IMUState, imu_topic, on_imu, qos_profile_sensor_data, raw=True
    )
    node.create_timer(0.02, flush)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        writer.close()


class BridgeManager:
    def __init__(self, path, processes):
        self.path = path
        self.processes = processes

    def check(self):
        for name, process in self.processes.items():
            if process.poll() is not None:
                raise RuntimeError(f"{name} sensor bridge stopped (exit code {process.returncode})")

    def close(self):
        for process in self.processes.values():
            if process.poll() is None:
                process.terminate()
        for process in self.processes.values():
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


def create_shared_file():
    base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    if base is None:
        import tempfile

        base = tempfile.gettempdir()
    path = os.path.join(base, f"stepjepa_sensors_{os.getpid()}_{time.monotonic_ns()}.bin")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, SHM_SIZE)
    finally:
        os.close(fd)
    return path


def start_sensor_bridge(
    *,
    depth_topic,
    info_topic,
    lowstate_topic,
    odom_topic="",
    joystick_topic="",
    sdk2_interface="",
    sdk2_binary="",
    imu_topic="/secondary_imu",
):
    if bool(sdk2_interface) != bool(sdk2_binary):
        raise ValueError("Supply both SDK2 interface and read-only binary")
    if sdk2_binary:
        sdk2_binary = str(Path(sdk2_binary).resolve(strict=True))
    path = create_shared_file()
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(part for part in (str(root), env.get("PYTHONPATH", "")) if part)

    def die_with_parent():
        try:
            import ctypes

            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
        except Exception:
            pass

    base = [sys.executable, "-m", "deploy.shared_sensors"]
    common = {"cwd": str(root), "env": env, "preexec_fn": die_with_parent}
    camera = subprocess.Popen(
        base + ["camera", path, "--depth-topic", depth_topic, "--info-topic", info_topic],
        **common,
    )
    robot = subprocess.Popen(
        base
        + [
            "robot",
            path,
            "--sdk2-interface",
            sdk2_interface,
            "--sdk2-binary",
            sdk2_binary,
            "--lowstate-topic",
            lowstate_topic,
            "--odom-topic",
            odom_topic or "",
            "--joystick-topic",
            joystick_topic or "",
        ],
        **common,
    )
    processes = {"camera": camera, "robot": robot}
    if imu_topic:
        processes["torso"] = subprocess.Popen(
            base + ["torso", path, "--imu-topic", imu_topic], **common
        )
    return BridgeManager(path, processes)


def _main():
    import argparse

    parser = argparse.ArgumentParser(description="StepJEPA shared-memory sensor bridge")
    parser.add_argument("role", choices=("camera", "robot", "torso"))
    parser.add_argument("path")
    parser.add_argument("--depth-topic", default="/camera/camera/depth/image_rect_raw")
    parser.add_argument("--info-topic", default="/camera/camera/depth/camera_info")
    parser.add_argument("--sdk2-interface", default="")
    parser.add_argument("--sdk2-binary", default="")
    parser.add_argument("--lowstate-topic", default="/lowstate")
    parser.add_argument("--odom-topic", default="")
    parser.add_argument("--joystick-topic", default="")
    parser.add_argument("--imu-topic", default="/secondary_imu")
    args = parser.parse_args()
    global _trace
    if "STEPJEPA_D_TAP_V1" in os.environ:
        from .telemetry.capture import bridge
        _trace = bridge(args.role)
    if args.role == "camera":
        camera_bridge_main(args.path, args.depth_topic, args.info_topic)
    elif args.role == "robot":
        robot_bridge_main(
            args.path,
            args.lowstate_topic,
            args.odom_topic,
            args.joystick_topic,
            args.sdk2_interface,
            args.sdk2_binary,
        )
    else:
        torso_bridge_main(args.path, args.imu_topic)


if __name__ == "__main__":
    _main()
