"""In-memory diagnostic for the four verified historical G1 MCAP streams.

No I/O, ROS, estimator or drivers. Pass validated CDR-decoded cloud data and
integer header stamps in record order. Only summary() results may be shared.
"""

from operator import index
import numpy as np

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


def _stats(ns):
    if not len(ns):
        return None
    return (np.percentile(ns, [0, 5, 50, 95, 100]) / 1e6).tolist()


class ScanCheck:
    """Little-endian 22 B layout only. Caller must verify fields and endianness."""

    def __init__(self):
        self.ends = dict(raw=[], blind=[], voxel_proxy=[])
        self.counts = [0, 0, 0]
        self.invalid_xyz = 0
        self.previous = -1

    def add(self, header_ns, data, width, height, row_step):
        t = index(header_ns)
        if t <= self.previous or width < 1 or height < 1 or row_step < width * 22:
            raise ValueError("Bad header order or dimensions")
        buf = memoryview(data)
        if buf.nbytes != height * row_step:
            raise ValueError("Bad payload length")
        points = np.ndarray(
            (height, width), LAYOUT, buffer=buf, strides=(row_step, 22)
        ).ravel()
        ns = points["time"]
        if (
            not np.isfinite(ns).all()
            or ns[0] < 0
            or ns[-1] > 2e8
            or ns[-1] < 1e6
            or (np.diff(ns) <= 0).any()
        ):
            raise ValueError("Expected increasing raw nanosecond offsets")
        xyz = np.column_stack([points[k] for k in ("x", "y", "z")])
        finite = np.isfinite(xyz).all(axis=1)
        keep = finite & ((xyz * xyz).sum(axis=1) > 0.25)
        # Upstream stores offsets as float32 milliseconds. No stride of three.
        ms = ns[keep] * np.float32(1e-6)
        # Approximate leaf-mean curvature only. This does not emulate PCL bitwise.
        if len(ms):
            cells = np.floor(xyz[keep] * 2).astype(np.int64)
            _, group, size = np.unique(
                cells, axis=0, return_inverse=True, return_counts=True
            )
            voxel_ms = np.bincount(group.ravel(), weights=ms) / size
        else:
            voxel_ms = np.empty(0)
        self.previous = t
        self.invalid_xyz += int((~finite).sum())
        for j, (key, values) in enumerate(zip(self.ends, (ns, ms, voxel_ms))):
            self.counts[j] += len(values)
            scale = 1 if j == 0 else 1_000_000
            bounds = None
            if len(values):
                bounds = (
                    t + round(float(values.min()) * scale),
                    t + round(float(values.max()) * scale),
                )
            self.ends[key].append(bounds)

    def summary(self, imu_headers_ns):
        imu = np.asarray(imu_headers_ns)
        if (
            imu.ndim != 1
            or imu.dtype != np.int64
            or len(imu) < 2
            or imu[0] < 0
            or (np.diff(imu) <= 0).any()
            or self.previous < 0
        ):
            raise ValueError("Need scans and increasing int64 IMU header times")
        out = dict(frames=len(self.ends["raw"]), invalid_xyz=self.invalid_xyz)
        for key, n in zip(self.ends, self.counts):
            spans = self.ends[key]
            gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:]) if a and b]
            row = dict(
                points=n,
                empty=spans.count(None),
                adjacent=len(gaps),
                negative=sum(g < 0 for g in gaps),
                zero=gaps.count(0),
                gap_ms_min_p05_p50_p95_max=_stats(gaps),
            )
            out[key] = row
        # Only under a common C/I sensor clock assumption. No host time subtraction.
        windows = [s for s in self.ends["blind"] if s]
        after, bracket = [], []
        for first, last in windows:
            i = np.searchsorted(imu, last)
            if first >= imu[0] and 0 < i < len(imu):
                after.append(imu[i] - last)
                bracket.append(imu[i] - imu[i - 1])
        out["conditional_imu"] = dict(
            covered=len(after),
            missing=len(windows) - len(after),
            first_at_or_after_end_ms_min_p05_p50_p95_max=_stats(after),
            end_bracket_ms_min_p05_p50_p95_max=_stats(bracket),
        )
        return out
