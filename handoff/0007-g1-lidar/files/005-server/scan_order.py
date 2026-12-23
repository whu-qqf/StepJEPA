"""Offline G1 archive check. Never publishes, writes files or edits input scans."""

import ctypes as ct
import operator
from pathlib import Path

import numpy as np

DT = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("ring", "<u2"),
        ("time", "<f4"),
    ]
)


def offsets_ms(points):
    """Only for the verified raw G1 22-byte layout, never auto-detect units."""
    ns = points["time"]
    if (
        points.dtype != DT
        or ns.ndim != 1
        or not 2 <= len(ns) <= 1_000_000
        or not np.isfinite(ns).all()
        or ns[0] < 0
        or not 1e6 <= ns[-1] <= 2e8
        or np.any(np.diff(ns) <= 0)
        or np.median(np.diff(ns)) != 5000
    ):
        raise ValueError(
            "Expected original increasing offsets in ns at 5 us median spacing"
        )
    return ns * np.float32(1e-6)


def _ms(values):
    if not values:
        return None
    return (np.percentile(values, [0, 5, 50, 95, 100]) / 1e6).tolist()


class OrderCheck:
    """Use only a locally built, reviewed library. None enables NumPy proxy only."""

    def __init__(self, library=None):
        self.filter = None
        if library is not None:
            fn = ct.CDLL(str(Path(library).resolve(strict=True))).pcl_times
            fn.argtypes = [
                np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS"),
                ct.c_size_t,
                np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS"),
            ]
            fn.restype = ct.c_int
            self.filter = fn
        self.previous = -1
        self.frontier = None
        self.gaps = []
        self.end_lag = []
        self.rejected = []
        self.count = self.retained = self.partial_discard = 0

    def _reduce(self, rows, mask, ms):
        if self.filter is not None:
            out = np.empty(len(rows), dtype=np.float32)
            n = self.filter(rows, len(rows), out)
            if not 0 < n <= int(mask.sum()):
                raise ValueError(f"Unexpected PCL result {n}")
            return out[:n]
        leaves = np.floor(rows[mask, :3] * 2).astype(np.int64)
        _, group, size = np.unique(
            leaves, axis=0, return_inverse=True, return_counts=True
        )
        return np.sort(np.bincount(group.ravel(), weights=ms[mask]) / size)

    def add(self, header_ns, data, width, height, row_step):
        t = operator.index(header_ns)
        if (
            t <= self.previous
            or height != 1
            or row_step != width * 22
            or memoryview(data).nbytes != row_step
        ):
            raise ValueError(
                "Expected ordered single-row raw G1 clouds without padding"
            )
        pts = np.frombuffer(data, dtype=DT)
        ms = offsets_ms(pts)
        rows = np.ascontiguousarray(
            np.column_stack([pts[k] for k in ("x", "y", "z", "intensity", "time")]),
            dtype=np.float32,
        )
        xyz = rows[:, :3]
        r2 = (xyz * xyz).sum(axis=1)
        if not np.isfinite(r2).all() or np.any(r2 > 300**2):
            raise ValueError("Unexpected xyz")
        mask = r2 > 0.25
        if not mask.any():
            raise ValueError(
                "Empty scan after blind filter, stop rather than join boundaries"
            )
        times = self._reduce(rows, mask, ms)
        # Round relative times before integer addition, avoiding epoch float rounding.
        off = np.rint(times.astype(np.float64) * 1e6).astype(np.int64)
        first, last = t + int(off[0]), t + int(off[-1])
        if first < 0 or last <= t or np.any(np.diff(off) < 0):
            raise ValueError("Invalid output times")
        lag = round(float(ms[mask].max()) * 1e6) - int(off[-1])
        if lag < -1000:
            raise ValueError("Unexpected voxel time beyond scan end")
        drop = 0
        if self.frontier is not None:
            if last <= self.frontier:
                raise ValueError("Whole scan stale, cannot use partial-overlap model")
            self.gaps.append(first - self.frontier)
            drop = int(np.searchsorted(off, self.frontier - t, side="right"))
        self.rejected.append(drop)
        self.count += len(off)
        self.retained += int(mask.sum())
        self.partial_discard += int(drop > 0)
        self.end_lag.append(lag)
        self.previous = t
        self.frontier = last

    def summary(self):
        if not self.gaps:
            raise ValueError("Need at least two scans")
        return dict(
            mode="PCL" if self.filter is not None else "proxy",
            frames=len(self.end_lag),
            blind_points=self.retained,
            voxels=self.count,
            negative=sum(g < 0 for g in self.gaps),
            zero=self.gaps.count(0),
            gap_ms=_ms(self.gaps),
            blind_end_minus_last_voxel_ms=_ms(self.end_lag),
            hypothetical_nonnew_voxels=sum(self.rejected),
            hypothetical_nonnew_pct=100 * sum(self.rejected) / self.count,
            affected_frames=self.partial_discard,
            max_nonnew_per_frame=max(self.rejected),
        )


def self_test(library=None):
    obj = OrderCheck(library)
    x = np.zeros(20000, dtype=DT)
    x["time"] = 5000 * np.arange(1, len(x) + 1)
    x["x"] = 0.5
    x["x"][[0, 1, 2, 19997, 19998]] = [1, 1.1, 2, 3, 3.1]
    start = 1800000000000000001
    for shift in [0, 99_000_000, 200_000_000]:
        obj.add(start + shift, x.tobytes(), len(x), 1, x.nbytes)
    row = obj.summary()
    if (
        row["negative"],
        row["voxels"],
        row["blind_points"],
        row["hypothetical_nonnew_voxels"],
    ) != (1, 9, 15, 2):
        raise AssertionError(row)
    np.testing.assert_allclose(row["gap_ms"][0], -0.985, atol=0.00002)
    np.testing.assert_allclose(
        row["blind_end_minus_last_voxel_ms"][0], 0.0025, atol=0.00002
    )
    for scale in [1e-9, 1e-3, 1e3, 0]:
        bad = x.copy()
        bad["time"] *= scale
        try:
            offsets_ms(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid scale accepted")
    return row


if __name__ == "__main__":
    import sys

    print(self_test(*sys.argv[1:]))
