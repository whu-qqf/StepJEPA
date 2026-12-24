"""Local QA for 001 imu_trajectory.csv. Reports relative metrics only."""
import argparse
import json
from pathlib import Path
import numpy as np


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def metrics(a, window=3.0):
    if (a.ndim != 2 or a.shape[1] != 14 or len(a) < 10 or
            not np.isfinite(a).all() or not np.all(np.diff(a[:, 0]) == 1)
            or not np.all(np.diff(a[:, 1]) > 0)):
        raise ValueError("Check trajectory layout, continuity and time")
    t, p, r = a[:, 1], a[:, 2:5], a[:, 5:].reshape(-1, 3, 3)
    if not 0 < window < (t[-1]-t[0])/2:
        raise ValueError("Two non-overlapping windows required")
    if (not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-6, rtol=0)):
        raise ValueError("Invalid map from IMU rotation")
    yaw = np.arctan2(r[:, 1, 0], r[:, 0, 0])
    out = dict(window_s=window, samples=len(t), duration_s=t[-1]-t[0],
               max_gap_ms=1000*np.diff(t).max())
    centers = []
    for name, select in [('start', t-t[0] < window), ('end', t[-1]-t < window)]:
        if select.sum() < 5 or np.min(np.linalg.norm(r[select, :2, 0], axis=1)) < 0.3:
            raise ValueError("Insufficient samples or unreliable projected IMU X")
        center = np.median(p[select], axis=0)
        heading = np.angle(np.mean(np.exp(1j*yaw[select])))
        centers.append((center, heading))
        out[name] = dict(n=int(select.sum()),
                         spread_p95_mm=1000*np.percentile(np.linalg.norm(p[select]-center, axis=1), 95),
                         yaw_spread_p95_deg=np.degrees(np.percentile(abs(wrap(yaw[select]-heading)), 95)))
    delta = centers[1][0]-centers[0][0]
    out.update(horizontal_mm=1000*np.linalg.norm(delta[:2]), vertical_abs_mm=1000*abs(delta[2]),
               separation_mm=1000*np.linalg.norm(delta),
               yaw_delta_deg=np.degrees(wrap(centers[1][1]-centers[0][1])))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--window", type=float, default=3.0)
    args = parser.parse_args()
    with args.trajectory.open() as f:
        expected = ["scan", "packed_end_s", "x_m", "y_m", "z_m"] + [
            f"R{i}{j}" for i in range(3) for j in range(3)]
        if f.readline().strip().split(",") != expected:
            raise ValueError("Expected 001 imu_trajectory.csv")
        rows = np.loadtxt(f, delimiter=",")
    print(json.dumps(metrics(rows, args.window), allow_nan=False, indent=2))
