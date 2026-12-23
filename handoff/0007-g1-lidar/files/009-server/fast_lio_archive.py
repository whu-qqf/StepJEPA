"""Local files only. Pack C/I records, summarize offline FAST-LIO core output."""

import json
import struct
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .fast_lio_input import MS, LAYOUT, FastInput, prepare, _time
else:
    from fast_lio_input import MS, LAYOUT, FastInput, prepare, _time


def pack(path, clouds, imu_header_ns, imu_log_ns, gyro, acc):
    """Stream original PointCloud2 messages with ns header/log, unscaled I vectors."""
    ih, il = _time(imu_header_ns), _time(imu_log_ns)
    gyro, acc = np.asarray(gyro), np.asarray(acc)
    if not (
        gyro.shape == acc.shape == (len(ih), 3)
        and len(ih) == len(il)
        and np.isfinite(gyro).all()
        and np.isfinite(acc).all()
        and 0.8 < np.median(np.linalg.norm(acc[:200], axis=1)) < 1.2
    ):
        raise ValueError("Expected raw IMU, gyro rad/s and accel near 1 g at rest")
    a = FastInput()
    origin = int(ih[0]) - 1_000_000_000
    with Path(path).open("xb") as f:
        f.write(struct.pack("<III", 0x31524947, 0, len(ih)))
        f.write(
            np.column_stack(((ih - origin) * 1e-9, gyro, acc)).astype("<f8").tobytes()
        )
        for h, log, msg in clouds:
            args = msg.data, msg.width, msg.height, msg.row_step
            a.add(h, log, *args)
            xyz, intensity, t = prepare(*args)
            if not np.isfinite(intensity).all() or not 6 <= len(t) < 100000:
                raise ValueError("Invalid cloud")
            f.write(struct.pack("<dI", (int(h) - origin) * 1e-9, len(t)))
            f.write(np.column_stack((xyz, intensity, t)).astype("<f4").tobytes())
        stats = a.summary(ih, il)
        end = np.array([r[3] for r in a.rows], dtype=np.int64)
        if end[-1] > ih[-1] or len(end) > 2000 or len(ih) > 50000:
            raise ValueError("Unexpected coverage or size")
        f.seek(4)
        f.write(struct.pack("<I", len(end)))
    return dict(
        ih=ih,
        il=il,
        origin=origin,
        end=end,
        cl=np.array([r[1] for r in a.rows]),
        stats=stats,
    )


def read_rows(path, data):
    rows = []
    done = 0
    end = data["end"]
    with Path(path).open() as f:
        for line in f:
            if line.startswith("ROW "):
                rows.append([float(v) for v in line.split()[1:]])
            if line.strip() == f"REPLAY_END {len(end)}":
                done += 1
    x = np.asarray(rows)
    if done != 1 or x.ndim != 2 or x.shape[1] != 34 or not np.isfinite(x).all():
        raise ValueError("Missing, malformed or non-finite output")
    k = np.arange(len(end) - len(x), len(end))
    if k[0] < 3 or not np.array_equal(k, x[:, 0]) or (x[:, 4] <= 0).any():
        raise ValueError("Check initialization and scan continuity")
    np.testing.assert_allclose(
        x[:, 1], (end[k] - data["origin"]) * 1e-9, rtol=0, atol=1.1e-9
    )
    np.testing.assert_allclose(np.linalg.norm(x[:, 14:18], axis=1), 1, atol=1e-7)
    return x


def pct(x):
    return np.percentile(x, [5, 50, 95, 100]).tolist() if len(x) else None


def summarize(data, path):
    x = read_rows(path, data)
    ih, il, end, cl = (data[k] for k in ["ih", "il", "end", "cl"])
    k = x[:, 0].astype(int)
    right = np.searchsorted(ih, end)
    ready = np.maximum(cl, il[right])
    # Cost includes map updates. Serial dispatch, without ROS timer or input I/O.
    finish = np.empty(len(x), dtype=np.int64)
    last = 0
    for j, n in enumerate(k):
        last = max(last, int(ready[n])) + int(np.ceil(x[j, 2] * MS))
        finish[j] = last
    # Same 50 Hz phase as 008; exclude unmatched first scan(s).
    first_covered = data["stats"]["frames"] - data["stats"]["covered"]
    if first_covered > 1:
        raise ValueError("Unexpected startup")
    ticks = np.arange(
        ready[first_covered], min(cl[-1], il[-1]) + 1, 20 * MS, dtype=np.int64
    )
    j = np.searchsorted(finish, ticks, side="right") - 1
    hi = np.searchsorted(il, ticks[j >= 0], side="right") - 1
    j = j[j >= 0]
    if not len(j):
        raise ValueError("No available updates")
    lo = np.searchsorted(ih, end[k[j]], side="right") - 1
    if (lo < 0).any() or (ih[hi] < end[k[j]]).any():
        raise ValueError("Noncausal window")
    di = np.diff(ih)
    gaps = np.array([di[a:b].max(initial=0) for a, b in zip(lo, hi)])
    span = (ih[hi] - end[k[j]]) / MS
    # Compare scan-level innovations for intervals with vs without a >10ms gap.
    prev = np.searchsorted(ih, end[k - 1], side="right") - 1
    upto = np.searchsorted(ih, end[k], side="right") - 1
    cross = np.array([di[a:b].max(initial=0) for a, b in zip(prev, upto)]) > 10 * MS
    speed = np.linalg.norm(x[:, 11:14], axis=1)
    out = dict(
        scans=len(end),
        updates=len(x),
        startup=int(k[0]),
        core_ms=pct(x[:, 2]),
        over_100ms=int((x[:, 2] > 100).sum()),
        finish_minus_ready_ms=pct((finish - ready[k]) / MS),
        down=pct(x[:, 3]),
        effective=pct(x[:, 4]),
        mean_plane_residual_m=pct(x[:, 5]),
        correction_mps=pct(x[:, 6]),
        acc_scale=pct(x[:, 7]),
        imu_speed_mps=pct(speed),
        early_speed_mps=pct(speed[x[:, 1] - x[0, 1] < 0.5]),
        late_speed_mps=pct(speed[x[-1, 1] - x[:, 1] < 0.5]),
        delta_mount_m=pct(
            np.linalg.norm(x[:, 27:30] - [-0.011, -0.02329, 0.04412], axis=1)
        ),
        delta_mount_deg=pct(np.rad2deg(2 * np.arccos(np.clip(abs(x[:, 33]), 0, 1)))),
        queries=len(ticks),
        available=len(j),
        span_ms=pct(span),
        span_gt_150=int((span > 150).sum()),
        gap_gt_10=int((gaps > 10 * MS).sum()),
        gap_gt_20=int((gaps > 20 * MS).sum()),
    )
    for name, mask in [("scan_gap_gt10", cross), ("scan_gap_le10", ~cross)]:
        out[name] = dict(
            n=int(mask.sum()),
            correction_mps=pct(x[mask, 6]),
            residual_m=pct(x[mask, 5]),
        )
    return out


def motion(t):
    w = np.pi / 2
    u = np.clip(t - 1, 0, 4)
    return (
        0.2 * (1 - np.cos(w * u)),
        0.2 * w * np.sin(w * u),
        np.where((t >= 1) & (t < 5), 0.2 * w * w * np.cos(w * u), 0),
    )


def synthetic(path, scene="planes", seed=77, gaps=True):
    from types import SimpleNamespace

    h = np.arange(1241, dtype=np.int64) * 5 * MS
    if gaps:
        h = h[~np.isin(np.arange(len(h)) % 67, [24, 25])]
    a = np.zeros((len(h), 3))
    a[:, 2] = 1
    a[:, 0] = motion(h * 1e-9)[2] / 9.81

    def clouds():
        rng = np.random.default_rng(seed)
        limit = {"planes": 2, "corners": 3}[scene]
        p = np.zeros(19992, dtype=LAYOUT)
        p["time"] = np.arange(1, len(p) + 1) * 5000
        p["ring"] = np.arange(len(p)) % 4
        p["intensity"] = 1
        for k in range(60):
            t = k * 100 * MS
            world = rng.uniform(-limit, limit, (len(p), 3))
            rows = np.arange(len(p))
            world[rows, (rows // 3) % 3] = np.where((rows // 9) % 2 == 0, -3, 3)
            world[:, 0] -= motion((t + p["time"].astype(float)) * 1e-9)[0]
            p["x"], p["y"], p["z"] = (world - [-0.011, -0.02329, 0.04412]).T
            yield (
                t,
                t + 95 * MS,
                SimpleNamespace(data=p, width=len(p), height=1, row_step=p.nbytes),
            )

    return pack(path, clouds(), h, h + 2 * MS, np.zeros_like(a), a)


def evaluate(data, path):
    x = read_rows(path, data)
    truth = motion(x[:, 1] - 1)[1]
    delta = np.linalg.norm(
        x[:, 11:14] - np.column_stack((truth, truth * 0, truth * 0)), axis=1
    )
    out = summarize(data, path)
    out["error_mps"] = pct(delta)
    out["vx_range"] = [float(min(x[:, 11])), float(max(x[:, 11]))]
    out["synthetic_target_met"] = bool(
        len(x) == 57
        and np.percentile(delta, 95) <= 0.05
        and min(x[:, 11]) < -0.2
        and max(x[:, 11]) > 0.2
    )
    return out


if __name__ == "__main__":
    import tempfile

    if (
        len(sys.argv) != 4
        or sys.argv[1] not in ("generate", "verify")
        or sys.argv[2] not in ("planes", "corners")
    ):
        raise SystemExit("generate SCENE INPUT or verify SCENE OUTPUT")
    if sys.argv[1] == "generate":
        synthetic(sys.argv[3], sys.argv[2])
    else:
        with tempfile.TemporaryDirectory() as d:
            data = synthetic(Path(d) / "control.bin", sys.argv[2])
        out = evaluate(data, sys.argv[3])
        print(json.dumps(out, allow_nan=False, indent=2))
        if not out["synthetic_target_met"]:
            raise SystemExit("synthetic target missed")
        print("OFFLINE_CORE_SYNTHETIC_OK")
