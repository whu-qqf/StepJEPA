"""Read-only timing adapter for the verified A_02 and B_03 archive layout.

No ROS, files, devices or filter. C/I headers are conditionally treated as one
clock. MCAP log times form a separate clock used only for arrival-order tests.
"""

from operator import index
import numpy as np

MS = 1_000_000
LAYOUT = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("ring", "<u2"),
        ("time", "<f4"),
    ]
)


def prepare(data, width, height, row_step):
    """Raw G1 PointCloud2 to filter input. Caller must check fields + little endian.
    Unknown tags are assumed eligible. Never synthesize a Livox return tag.
    """
    if not (
        height == 1
        and 4096 <= width <= 1_000_000
        and row_step == 22 * width == memoryview(data).nbytes
    ):
        raise ValueError("Expected unpadded single row G1 cloud")
    pts = np.frombuffer(data, dtype=LAYOUT)
    t = pts["time"]
    if (
        not np.isfinite(t).all()
        or t[0] < 0
        or t[-1] > 200e6
        or np.any(np.diff(t) <= 0)
        or np.median(np.diff(t)) != 5000
        or np.any(pts["ring"] >= 4)
    ):
        raise ValueError("Expected raw relative ns at 5 us median spacing, rings 0..3")
    # df4772e avia_handler, non-feature path: i starts at 1, ++valid_num,
    # then modulo 3. All 4 rings pass under the explicit missing-tag assumption.
    # pl_full[i-1] stays zero at this stride, so >0.5 m implies not a duplicate of it.
    picked = pts[3::3]
    xyz = np.column_stack([picked[k] for k in ("x", "y", "z")])
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite coordinates")
    keep = (xyz * xyz).sum(axis=1) > 0.25
    if keep.sum() < 2:
        raise ValueError("Insufficient filtered points")
    kept = picked[keep]
    return xyz[keep], kept["intensity"], kept["time"] / np.float32(1e6)


def _time(values):
    x = np.asarray(values)
    if (
        x.dtype != np.int64
        or x.ndim != 1
        or len(x) < 2
        or x[0] < 0
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("Need increasing int64 ns")
    return x


def _stats(delta):
    if not len(delta):
        return None
    return (np.percentile(delta, [0, 5, 50, 95, 100]) / MS).tolist()


class FastInput:
    def __init__(self):
        self.rows = []
        self.points = 0
        self.raw = 0
        self.mean = 0.0

    def add(self, header_ns, log_ns, data, width, height, row_step):
        header_ns, log_ns = index(header_ns), index(log_ns)
        _, _, ms = prepare(data, width, height, row_step)
        dt = float(ms[-1])
        if dt < self.mean * 0.5:
            raise ValueError("FAST-LIO mean-duration fallback would be needed")
        self.mean += (dt - self.mean) / (len(self.rows) + 1)
        self.points += len(ms)
        self.raw += width
        self.rows.append(
            (
                header_ns,
                log_ns,
                header_ns + round(float(ms[0]) * MS),
                header_ns + round(dt * MS),
            )
        )

    def summary(self, imu_header_ns, imu_log_ns):
        ih, il = _time(imu_header_ns), _time(imu_log_ns)
        if len(ih) != len(il) or len(self.rows) < 2:
            raise ValueError("Bad stream lengths")
        ch, cl, first, last = map(_time, zip(*self.rows))
        gaps = first[1:] - last[:-1]
        # Scan readiness, assuming common sensor headers. Filter compute time is excluded.
        right = np.searchsorted(ih, last)
        covered = (first >= ih[0]) & (right < len(ih))
        if covered.sum() < 2:
            raise ValueError("No joint coverage")
        right = right[covered]
        end = last[covered]
        wait = il[right] - cl[covered]
        ready = np.maximum(il[right], cl[covered])
        # What sensor time was available by each MCAP cloud record?
        prev = np.searchsorted(il, cl, side="right") - 1
        has = prev >= 0
        lead = last[has] - ih[prev[has]]
        out = dict(
            frames=len(ch),
            raw=int(self.raw),
            kept=self.points,
            negative=int((gaps < 0).sum()),
            gap_ms=_stats(gaps),
            end_period_ms=_stats(np.diff(last)),
            covered=len(end),
            cloud_before_covering_imu=int((wait > 0).sum()),
            signed_wait_log_ms=_stats(wait),
            cloud_end_minus_latest_imu_header_ms=_stats(lead),
            ready_interval_log_ms=_stats(np.diff(ready)),
            imu_header_gap_ms=_stats(np.diff(ih)),
            imu_log_gap_ms=_stats(np.diff(il)),
        )
        # Sample the record clock at 50 Hz. Never mix header and log timestamps.
        # IMU gap limits are experimental settings for this offline comparison.
        ticks = np.arange(ready[0], min(cl[-1], il[-1]) + 1, 20 * MS, dtype=np.int64)
        if not len(ticks):
            raise ValueError("No 50 Hz overlap")
        hi = np.searchsorted(il, ticks, side="right") - 1
        out["queries"] = len(ticks)
        out["since_imu_log_ms"] = _stats(ticks - il[hi])
        for budget in [0, 10, 40]:
            idx = np.searchsorted(ready + budget * MS, ticks, side="right") - 1
            live = idx >= 0
            j = idx[live]
            stop = hi[live]
            start = np.searchsorted(ih, end[j], side="right") - 1
            if (start < 0).any() or (stop < start).any() or (ih[stop] < end[j]).any():
                raise ValueError("Invalid correction window")
            span = ih[stop] - end[j]
            gaps_ns = np.diff(ih)
            longest = np.array(
                [gaps_ns[p:q].max(initial=0) for p, q in zip(start, stop)]
            )
            out[f"budget_{budget}_ms"] = dict(
                available=len(j),
                imu_span_header_ms=_stats(span),
                since_ready_log_ms=_stats(ticks[live] - ready[j]),
                span_over_150ms=int((span > 150 * MS).sum()),
                imu_gap_over_10ms=int((longest > 10 * MS).sum()),
                imu_gap_over_20ms=int((longest > 20 * MS).sum()),
            )
        return out


if __name__ == "__main__":
    p = np.zeros(20000, dtype=LAYOUT)
    p["time"] = 5000 * np.arange(1, len(p) + 1)
    p["x"] = 1.0
    p["x"][3] = 0.5
    p["ring"] = np.arange(len(p)) % 4
    args = (p.tobytes(), len(p), 1, p.nbytes)
    _, _, ms = prepare(*args)
    np.testing.assert_allclose(
        [len(ms), ms[0], ms[-1]], [6665, 0.035, 99.995], atol=1e-5
    )
    a = FastInput()
    epoch = 1800000000000000001
    for n in range(4):
        a.add(epoch + n * 100 * MS, (n * 100 + 80) * MS, *args)
    h = np.arange(101, dtype=np.int64) * 5 * MS
    r = a.summary(h + epoch, h + 2 * MS)
    if (
        r["covered"] != 4
        or r["cloud_before_covering_imu"] != 4
        or r["signed_wait_log_ms"][2] != 22
    ):
        raise AssertionError(r)
    print("FAST_INPUT_SYNTHETIC_OK")
