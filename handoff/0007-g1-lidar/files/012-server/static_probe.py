"""G1 read-only MID360 diagnostic. No policy, controller, TF, or odometry output."""

import json
import struct
import subprocess
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import monotonic_ns as now

import numpy as np
from fast_lio_archive import motion, synthetic
from fast_lio_input import MS, prepare
from fast_lio_query import convert, integrate, norm, pct, rot

FLIP = rot(np.array([0, 0.593412, 0])) @ np.diag([1, -1, -1])
MOUNT = np.array([0.053498, 0.012898, 0.310516]) - FLIP @ [-0.011, -0.02329, 0.04412]


def require(test, why):
    if not test:
        raise ValueError(why)


@contextmanager
def reader():
    with subprocess.Popen(
        [str(Path(__file__).with_name("stream").resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as p:
        with ThreadPoolExecutor(max_workers=1) as pool:

            def exchange(k, packet):
                if packet:
                    p.stdin.write(packet)
                    p.stdin.flush()
                row = None
                for line in p.stdout:
                    if line.startswith(b"ROW "):
                        x = np.array(line.split()[1:], dtype=float)
                        require(
                            row is None
                            and x.shape == (34,)
                            and np.isfinite(x).all()
                            and x[0] == k - 1
                            and abs(norm(x[14:18]) - 1) < 1e-6,
                            "invalid ROW",
                        )
                        row = x
                    if line.startswith(b"READY "):
                        require(
                            int(line.split()[1]) == k and (k <= 3 or row is not None),
                            "stream continuity",
                        )
                        return row
                raise RuntimeError("reader stopped")

            try:
                pool.submit(exchange, 0, None).result(5)
                yield lambda k, b: pool.submit(exchange, k, b)
                p.stdin.write(bytes(4))
                p.stdin.flush()
                require(p.wait(timeout=3) == 0, "reader exit")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()


def packet(samples, start, pts):
    return (
        struct.pack("<I", len(samples))
        + np.asarray(samples, dtype="<f8").tobytes()
        + struct.pack("<dI", start, len(pts))
        + np.asarray(pts, dtype="<f4").tobytes()
    )


def estimate(x, headers, data, anchor, body):
    v, R, gap = integrate(
        headers,
        data[:, :3],
        data[:, 3:],
        np.array([anchor]),
        np.array([len(headers) - 1]),
        x[None],
    )
    vc, vi, rel = convert(v, R, *np.asarray(body, dtype=float)[:, None, :], FLIP, MOUNT)
    require(np.isfinite(vc).all(), "invalid pelvis velocity")
    return v[0], vc[0], float(norm(rel[0])), int(gap[0])


def test():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "planes.bin"
        meta = synthetic(f)
        with f.open("rb") as r, reader() as send:
            r.seek(12)
            a = np.fromfile(r, "<f8", 7 * len(meta["ih"])).reshape(-1, 7)
            left = 0
            errors = []
            for k, end in enumerate(meta["end"]):
                start, n = struct.unpack("<dI", r.read(12))
                pts = np.fromfile(r, "<f4", n * 5).reshape(n, 5)
                right = np.searchsorted(meta["ih"], end) + 1
                x = send(k + 1, packet(a[left:right], start, pts)).result(3)
                left = right
                if x is not None:
                    require(abs(x[1] - 1 - end * 1e-9) < 1e-9, "end time")
                    h = meta["ih"][: right + 8]
                    v, vc, _, _ = estimate(x, h, a[: len(h), 1:], end, np.zeros((3, 3)))
                    truth = [motion(h[-1] * 1e-9)[1], 0, 0]
                    errors.append(norm(v - truth))
                    require(abs(norm(vc) - norm(v)) < 1e-10, "rotation")
            require(len(errors) == 57 and pct(errors)[2] < 0.05, "synthetic control")
            return dict(updates=len(errors), prop_error_mps=pct(errors))


def stamp(msg):
    t = msg.header.stamp
    return int(t.sec) * 1000000000 + int(t.nanosec)


def xyz(v):
    return v.x, v.y, v.z


def cloud(msg):
    layout = [(f.name, f.offset, f.datatype, f.count) for f in msg.fields]
    require(
        not msg.is_bigendian
        and msg.point_step == 22
        and layout
        == [
            ("x", 0, 7, 1),
            ("y", 4, 7, 1),
            ("z", 8, 7, 1),
            ("intensity", 12, 7, 1),
            ("ring", 16, 4, 1),
            ("time", 18, 7, 1),
        ],
        "check live PointCloud2 layout",
    )
    p, i, t = prepare(msg.data, msg.width, msg.height, msg.row_step)
    require(
        6 <= len(t) < 100000 and np.isfinite(i).all() and 50 < t[-1] < 150,
        "scan size/time",
    )
    return np.column_stack([p, i, t])


class Probe:
    def __init__(self, send):
        self.send = send
        self.count = Counter()
        self.imu = deque(maxlen=500)
        self.body = deque(maxlen=500)
        self.dog = None
        self.cl = deque()
        self.pending = None
        self.last = None
        self.origin = None
        self.sent = -1
        self.cloud_h = -1
        self.skip = Counter()
        self.stats = []
        self.updates = []
        self.q0 = None
        self.maxq = 0.0

    def on_imu(self, m):
        t = now()
        h = stamp(m)
        w = xyz(m.angular_velocity)
        a = xyz(m.linear_acceleration)
        require(not self.imu or h > self.imu[-1][0], "IMU time reversal")
        require(
            0.5 < norm(np.array(a)) < 1.5 and norm(np.array(w)) < 0.5,
            "IMU units or motion",
        )
        self.imu.append((h, t, w + a))
        self.count["imu"] += 1

    def on_body(self, m):
        t = now()
        require(m.mode_pr == 0 and len(m.motor_state) >= 29, "G1 PR required")
        q = np.array([u.q for u in m.motor_state[:29]])
        dq = [m.motor_state[i].dq for i in (12, 13, 14)]
        g = m.imu_state.gyroscope
        if self.q0 is None:
            self.q0 = q
        diff = float(np.max(np.abs(q - self.q0)))
        require(
            diff < 0.10 and np.linalg.norm(g) < 0.5 and np.isfinite(dq).all(),
            "body motion or invalid",
        )
        self.maxq = max(self.maxq, diff)
        self.body.append((t, (q[12:15], dq, list(g))))
        self.count["body"] += 1

    def on_cloud(self, m):
        h = stamp(m)
        require(h > self.cloud_h and len(self.cl) < 4, "cloud backlog/time reversal")
        self.cloud_h = h
        pts = cloud(m)
        self.cl.append((h, h + round(float(pts[-1, -1]) * MS), pts))
        self.count["cloud"] += 1

    def on_dog(self, m):
        v = np.asarray(xyz(m.twist.twist.linear))
        require(np.isfinite(v).all(), "invalid odometry")
        self.dog = (now(), v)
        self.count["dog"] += 1

    def pump(self):
        if self.pending:
            job, end, at = self.pending
            require(now() - at < 1000 * MS, "core timeout")
            if not job.done():
                return
            x = job.result()
            self.pending = None
            if x is not None:
                require(
                    abs(x[1] - (end - self.origin) * 1e-9) < 2e-9, "IMU/cloud clock"
                )
                self.last = (x, end)
                self.updates.append((x[2], (now() - at) / MS, x[6], x[5]))
        if not self.cl or not self.imu:
            return
        start, end, pts = self.cl[0]
        if self.origin is None and start < self.imu[0][0]:
            self.cl.popleft()
            self.count["leading"] += 1
            return
        if self.imu[-1][0] < end + 2:
            return
        if self.origin is None:
            self.origin = start - 1_000_000_000
        batch = []
        for h, _, data in self.imu:
            if h > self.sent and h >= self.origin + 1:
                batch.append(((h - self.origin) * 1e-9, *data))
                self.sent = h
                if h >= end + 2:
                    break
        require(batch and self.sent >= end + 2, "missing scan coverage")
        self.cl.popleft()
        self.count["sent"] += 1
        b = packet(batch, (start - self.origin) * 1e-9, pts)
        self.pending = (self.send(self.count["sent"], b), end, now())

    def query(self, t):
        if self.last is None:
            self.skip["startup"] += 1
            return
        x, end = self.last
        h, rx, _ = self.imu[-1]
        if t - rx > 20 * MS or not 0 <= h - end <= 150 * MS:
            self.skip["stale"] += 1
            return
        pair = next((b for b in reversed(self.body) if b[0] <= rx), None)
        if pair is None or rx - pair[0] > 5 * MS:
            self.skip["body_gap"] += 1
            return
        window = list(self.imu)[-64:]
        if window[0][0] > end:
            self.skip["imu_bracket"] += 1
            return
        v, vc, rel, gap = estimate(
            x,
            np.array([u[0] for u in window], dtype=np.int64),
            np.array([u[2] for u in window]),
            end,
            pair[1],
        )
        if gap > 20 * MS:
            self.skip["imu_gap"] += 1
            return
        dog = None
        if self.dog and t - self.dog[0] <= 50 * MS:
            dog = float(norm(self.dog[1]))
        self.stats.append(
            (t, vc, norm(v), rel, (t - rx) / MS, (h - end) / MS, (now() - t) / MS, dog)
        )

    def summary(self, start):
        valid = [s for s in self.stats if s[0] - start >= 3_000 * MS]
        out = dict(
            counts=dict(self.count),
            invalid=dict(self.skip),
            valid=len(self.stats),
            after_3s=len(valid),
            updates=len(self.updates),
            max_q_change_rad=self.maxq,
        )
        if self.updates:
            out.update(
                core_ms=pct([x[0] for x in self.updates]),
                submit_to_result_ms=pct([x[1] for x in self.updates]),
                correction_mps=pct([x[2] for x in self.updates]),
            )
        if valid:
            t, v, vi, w, age, span, cost, dog = zip(*valid)
            other = [u for u in dog if u is not None]
            out.update(
                pelvis_mean_mps=np.mean(v, axis=0).tolist(),
                pelvis_norm_mps=pct(norm(v)),
                imu_norm_mps=pct(vi),
                waist_term_mps=pct(w),
                imu_callback_age_ms=pct(age),
                span_ms=pct(span),
                compute_ms=pct(cost),
                valid_interval_ms=pct(np.diff(t) / MS),
                dog_n=len(other),
                dog_norm_mps=pct(other),
            )
        return out


def run(probe, spin):
    start = now()
    deadline = start + 30000 * MS
    tick = start
    while now() < deadline:
        probe.pump()
        t = now()
        if t >= deadline:
            break
        if t >= tick:
            missed = (t - tick) // (20 * MS)
            probe.skip["missed"] += missed
            tick += (missed + 1) * 20 * MS
            probe.query(t)
        if t - start > 5000 * MS and (not probe.last or not probe.body):
            raise RuntimeError(
                "No usable live correction or body in 5 s: " + str(probe.count)
            )
        spin(timeout_sec=max(0, min(tick - now(), 2 * MS)) * 1e-9)
    if probe.pending:
        probe.pending[0].result(2)
        probe.count["pending_at_cutoff"] += 1
    return probe.summary(start)


def live():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, PointCloud2
    from unitree_hg.msg import LowState
    from nav_msgs.msg import Odometry

    with reader() as send:
        p = Probe(send)
        rclpy.init(args=[])
        node = ex = None
        try:
            node = rclpy.create_node(
                "stepjepa_static_lio_probe",
                use_global_arguments=False,
                enable_rosout=False,
                start_parameter_services=False,
            )
            ex = SingleThreadedExecutor()
            ex.add_node(node)
            for topic, kind, cb, depth in [
                ("/lowstate", LowState, p.on_body, 8),
                ("/utlidar/imu_livox_mid360", Imu, p.on_imu, 32),
                ("/utlidar/cloud_livox_mid360", PointCloud2, p.on_cloud, 2),
                ("/dog_odom", Odometry, p.on_dog, 2),
            ]:
                node.create_subscription(
                    kind,
                    topic,
                    cb,
                    QoSProfile(depth=depth, reliability=ReliabilityPolicy.BEST_EFFORT),
                )
            return run(p, ex.spin_once)
        finally:
            if ex is not None:
                ex.shutdown()
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    if sys.argv[1:] not in (["--self-test"], ["--static-30s"]):
        raise SystemExit(
            "Specify --self-test (no ROS) or --static-30s (subscriptions only)"
        )
    print(json.dumps(test(), allow_nan=False), flush=True)
    if sys.argv[1] == "--static-30s":
        out = live()
        print(json.dumps(out, allow_nan=False), flush=True)
        require(out["after_3s"] > 0, "No paired samples")
