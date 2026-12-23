"""DLIO observation only. No command topics, TF, deployment, or persistent raw data."""

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import numpy as np

from static_probe import Probe, require, packet, stamp, xyz, now, MS, FLIP, MOUNT
from fast_lio_archive import synthetic, motion, pct
from fast_lio_query import norm, convert, quat


@contextmanager
def core():
    with subprocess.Popen(
        [str(Path(__file__).with_name("dstream").resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        with ThreadPoolExecutor(max_workers=1) as pool:

            def exchange(k, data):
                if data:
                    proc.stdin.write(data)
                    proc.stdin.flush()
                x = None
                for line in proc.stdout:
                    if line.startswith(b"ROW "):
                        require(x is None, "duplicate")
                        x = np.array(line.split()[1:], float)
                        require(
                            x.shape == (20,)
                            and np.isfinite(x).all()
                            and x[0] == k - 1
                            and abs(norm(x[5:9]) - 1) < 1e-4
                            and x[16] in (0, 1),
                            "state",
                        )
                    if line.startswith(b"READY "):
                        require(int(line.split()[1]) == k, "sequence")
                        return x
                raise RuntimeError("DLIO exited")

            try:
                pool.submit(exchange, 0, None).result(5)
                yield lambda k, data: pool.submit(exchange, k, data)
                proc.stdin.write(bytes(4))
                proc.stdin.flush()
                require(proc.wait(timeout=5) == 0, "exit")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def predict(x, anchor, batch):
    # DLIO propagateState, right endpoint IMU, gyro then accelerometer bias fields.
    # Apply only to a temporary copy. The core advances independently at scan receipt.
    v = x[2:5].copy()
    a, b, c, d = x[5:9]
    wx, wy, wz, ax, ay, az = x[9:15]
    gap = 0
    for h, _, u in batch:
        require(h > anchor, "order")
        gap = max(gap, h - anchor)
        dt = (h - anchor) * 1e-9
        anchor = h
        gx, gy, gz, fx, fy, fz = u
        fx, fy, fz = fx * 9.81 - ax, fy * 9.81 - ay, fz * 9.81 - az
        i, j, k = 2 * (b * fz - c * fy), 2 * (c * fx - a * fz), 2 * (a * fy - b * fx)
        v[0] += (fx + d * i + b * k - c * j) * dt
        v[1] += (fy + d * j + c * i - a * k) * dt
        v[2] += (fz + d * k + a * j - b * i - 9.81) * dt
        i, j, k = (gx - wx) * dt * 0.5, (gy - wy) * dt * 0.5, (gz - wz) * dt * 0.5
        a, b, c, d = (
            a + d * i + b * k - c * j,
            b + d * j + c * i - a * k,
            c + d * k + a * j - b * i,
            d - a * i - b * j - c * k,
        )
        r = (a * a + b * b + c * c + d * d) ** -0.5
        a, b, c, d = a * r, b * r, c * r, d * r
    return v, quat(np.array([[a, b, c, d]]))[0], gap


def test():
    with tempfile.TemporaryDirectory() as tmp, core() as submit:
        f = Path(tmp) / "test.bin"
        m = synthetic(f)
        h = m["ih"]
        err = []
        prior = []
        with f.open("rb") as stream:
            stream.seek(12)
            data = np.fromfile(stream, "<f8", 7 * len(h)).reshape(-1, 7)
            left = 0
            previous = None
            for k, end in enumerate(m["end"]):
                t, n = struct.unpack("<dI", stream.read(12))
                points = np.fromfile(stream, "<f4", n * 5).reshape(n, 5)
                right = np.searchsorted(h, end) + 1
                x = submit(k + 1, packet(data[left:right], t, points)).result(5)
                if x is not None:
                    require(
                        abs(x[1] - data[right - 1, 0]) < 1e-9 and x[16] == 1,
                        "test state",
                    )
                    if previous is not None:
                        v, _, _ = predict(
                            previous,
                            h[left - 1],
                            [(h[j], 0, data[j, 1:]) for j in range(left, right)],
                        )
                        prior.append(norm(v - x[17:20]))
                    err.append(norm(x[2:5] - [motion(h[right - 1] * 1e-9)[1], 0, 0]))
                    previous = x
                left = right
        require(
            len(err) == 54
            and len(prior) == 53
            and max(prior) < 1e-5
            and pct(err)[2] < 0.05,
            "DLIO self-test",
        )
        return dict(
            updates=len(err), error_mps=pct(err), propagation_check_max=max(prior)
        )


def disagreement(pairs, start):
    # Split runs on any missing 50 Hz estimate or old odometry.
    t = np.array([s[0] for s in pairs], dtype=np.int64)
    d = norm(np.asarray([s[1] for s in pairs]).reshape(-1, 3))
    o = norm(np.asarray([s[7][1] for s in pairs]).reshape(-1, 3))
    out = dict(
        paired=len(t), dog_callback_age_ms=pct([(s[0] - s[7][0]) / MS for s in pairs])
    )
    for name, a, b in [("dog_low", o, d), ("dlio_low", d, o)]:
        ids = np.flatnonzero((a < 0.01) & (b > 0.05))
        runs = []
        for j in ids:
            if (
                not runs
                or (t[j] - start) // (20 * MS)
                != (t[runs[-1][-1]] - start) // (20 * MS) + 1
            ):
                runs.append([])
            runs[-1].append(j)
        r = max(runs, key=len, default=[])
        out[name] = dict(
            count=len(ids),
            runs=len(runs),
            longest_n=len(r),
            first_last_s=[(int(t[k]) - start) * 1e-9 for k in (r[0], r[-1])]
            if r
            else None,
        )
    return out


class Walk(Probe):
    def on_body(self, m):
        t = now()
        require(m.mode_pr == 0 and len(m.motor_state) >= 29, "expected PR")
        q = [u.q for u in m.motor_state[:29]]
        dq = [u.dq for u in m.motor_state[12:15]]
        g = list(m.imu_state.gyroscope)
        require(len(g) == 3 and np.isfinite(q + dq + g).all(), "body")
        if self.q0 is None:
            self.q0 = np.array(q)
        self.maxq = max(self.maxq, float(np.max(abs(self.q0 - q))))
        self.body.append((t, (q[12:15], dq, g)))
        self.count["body"] += 1

    def on_imu(self, m):
        t = now()
        h = stamp(m)
        u = xyz(m.angular_velocity) + xyz(m.linear_acceleration)
        require(np.isfinite(u).all() and (not self.imu or h > self.imu[-1][0]), "IMU")
        if not hasattr(self, "first_h"):
            self.first_h = h
        if h - self.first_h < 1000 * MS:
            require(
                0.5 < norm(u[3:]) < 1.5 and norm(u[:3]) < 0.5,
                "initialize while still, g units",
            )
        self.imu.append((h, t, u))
        self.count["imu"] += 1

    def on_dog(self, m):
        require(m.child_frame_id == "robot_center", "dog frame")
        super().on_dog(m)

    def pump(self):
        if self.pending:
            future, end, at = self.pending
            require(now() - at < 1000 * MS, "DLIO timeout")
            if not future.done():
                return
            x = future.result()
            self.pending = None
            if x is None:
                require(self.last is None, "lost scan")
            else:
                require(abs(x[1] - (self.sent - self.origin) * 1e-9) < 1e-9, "anchor")
                self.last = (x, self.sent)
                self.updates.append(
                    (x[15], (now() - at) / MS, norm(x[2:5] - x[17:20]), x[16])
                )
        # Reuse 012's scan dispatcher and IMU coverage checks.
        super().pump()

    def query(self, t):
        if not self.last:
            self.skip["startup"] += 1
            return
        x, anchor = self.last
        h, rx, _ = self.imu[-1]
        if not x[16]:
            self.skip["not_converged"] += 1
            return
        if t - rx > 20 * MS or not 0 <= h - anchor <= 150 * MS:
            self.skip["stale"] += 1
            return
        pair = next((s for s in reversed(self.body) if s[0] <= rx), None)
        if pair is None or rx - pair[0] > 5 * MS:
            self.skip["body_gap"] += 1
            return
        if self.imu[0][0] > anchor:
            self.skip["imu_bracket"] += 1
            return
        v, R, gap = predict(x, anchor, [s for s in self.imu if s[0] > anchor])
        if gap > 20 * MS:
            self.skip["imu_gap"] += 1
            return
        vc, _, rel = convert(
            v[None], R[None], *np.array(pair[1])[:, None, :], FLIP, MOUNT
        )
        require(np.isfinite(vc).all(), "pelvis")
        dog = self.dog if self.dog and t - self.dog[0] <= 50 * MS else None
        self.stats.append(
            (
                t,
                vc[0],
                norm(v),
                norm(rel[0]),
                (t - rx) / MS,
                (h - anchor) / MS,
                (now() - t) / MS,
                dog,
                h,
            )
        )

    def summary(self, start):
        out = dict(
            counts=dict(self.count),
            invalid=dict(self.skip),
            valid=len(self.stats),
            max_joint_change_rad=self.maxq,
            updates=len(self.updates),
        )
        if self.updates:
            ms, delay, correction, ok = zip(*self.updates)
            out.update(
                core_ms=pct(ms),
                submit_ms=pct(delay),
                correction_mps=pct(correction),
                unconverged=ok.count(0),
            )
        valid = [s for s in self.stats if s[0] >= start + 3000 * MS]
        out["after_3s"] = len(valid)
        if valid:
            t, v, vi, w, age, span, cost, dog, h = zip(*valid)
            intervals = np.diff(t) / MS
            out.update(
                interval_ms=pct(intervals),
                imu_age_ms=pct(age),
                span_ms=pct(span),
                query_ms=pct(cost),
                distinct_imu=len(set(h)),
                waist_term_mps=pct(w),
                imu_speed_mps=pct(vi),
                delta_mps=pct(norm(np.diff(v, axis=0))[intervals < 30]),
            )
            out["comparison"] = disagreement(
                [s for s in valid if s[7] is not None], start
            )
            out["seconds"] = []
            for i in range(3, 30):
                z = [s for s in valid if (s[0] - start) // (1000 * MS) == i]
                o = dict(second=i, n=len(z))
                if z:
                    v = np.array([s[1] for s in z])
                    o.update(
                        vx=float(v[:, 0].mean()),
                        vx_std=float(v[:, 0].std()),
                        speed_p95=pct(norm(v))[2],
                    )
                    pairs = [s for s in z if s[7] is not None]
                    if pairs:
                        dog = np.array([s[7][1] for s in pairs])
                        d = np.array([s[1] for s in pairs])
                        o.update(
                            paired=len(dog),
                            dog_unique=len({s[7][0] for s in pairs}),
                            paired_vx=float(d[:, 0].mean()),
                            dog_vx=float(dog[:, 0].mean()),
                            dog_vx_std=float(dog[:, 0].std()),
                            dog_speed_p95=pct(norm(dog))[2],
                            paired_speed_p95=pct(norm(d))[2],
                            paired_vx_std=float(d[:, 0].std()),
                            dog_low_only=int(
                                ((norm(dog) < 0.01) & (norm(d) > 0.05)).sum()
                            ),
                            dlio_low_only=int(
                                ((norm(d) < 0.01) & (norm(dog) > 0.05)).sum()
                            ),
                        )
                out["seconds"].append(o)
        return out


def run(probe, spin):
    start = now()
    tick = start
    deadline = start + 30_000 * MS
    marked = False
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
        if t - start >= 5_000 * MS and not marked:
            recent = [
                s for s in probe.stats if s[0] >= t - 1000 * MS and s[7] is not None
            ]
            require(
                len(recent) >= 35 and t - recent[-1][0] < 60 * MS,
                "insufficient paired estimates during warmup: "
                + str(probe.count)
                + str(probe.skip),
            )
            marked = True
            print("OBSERVING 5s / 30s", flush=True)
        if marked:
            require(
                t - probe.stats[-1][0] < 1000 * MS and t - probe.dog[0] < 1000 * MS,
                "no recent paired input",
            )
        spin(timeout_sec=max(0, min(tick - now(), 2 * MS)) * 1e-9)
    if probe.pending:
        probe.pending[0].result(2)
        probe.count["pending_at_cutoff"] += 1
    out = probe.summary(start)
    out["planned"] = 1500
    out["unaccounted_at_cutoff"] = 1500 - out["valid"] - sum(probe.skip.values())
    return out


def live():
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, PointCloud2
    from unitree_hg.msg import LowState
    from nav_msgs.msg import Odometry

    with core() as send:
        p = Walk(send)
        rclpy.init(args=[])
        node = ex = None
        try:
            node = rclpy.create_node(
                "stepjepa_dlio_observer",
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
    require(
        sys.argv[1:] in (["--self-test"], ["--observe-30s"]), "explicit mode required"
    )
    print(json.dumps(test(), allow_nan=False), flush=True)
    if sys.argv[1] == "--observe-30s":
        print("OBSERVATION STARTING, 30s", flush=True)
        print(json.dumps(live(), allow_nan=False), flush=True)
