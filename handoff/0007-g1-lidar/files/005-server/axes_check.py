"""Compare fixed I-to-T axis hypotheses using existing MCAP log_time only.

No calibration or delay fit. Input vectors are rows. Never writes or publishes.
"""

import numpy as np


def _ry(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotations():
    z = 3.1415
    c, s = np.cos(z), np.sin(z)
    mid = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ _ry(3.101)
    head = _ry(0.593412)
    return dict(
        identity=np.eye(3),
        urdf=mid,
        head_flip=head @ np.diag([1, -1, -1]),
        head_urdf=head @ mid,
    )


def _stream(t, w, a):
    t = np.asarray(t)
    if (
        t.ndim != 1
        or t.dtype != np.int64
        or len(t) < 2
        or t[0] < 0
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError("Need increasing int64 MCAP log times in ns")
    x = np.asarray(w, dtype=float)
    y = np.asarray(a, dtype=float)
    if (
        x.shape != (len(t), 3)
        or y.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite (n,3) vectors")
    return t, x, y


def _rms(x):
    return float(np.sqrt(np.mean(np.sum(x * x, axis=1)))) if len(x) else None


def compare(i_ns, i_gyro, i_acc, t_ns, t_gyro, t_acc):
    """I is the MID360 IMU, T is the torso IMU. Both gyro inputs rad/s."""
    i, w, a = _stream(i_ns, i_gyro, i_acc)
    t, u, b = _stream(t_ns, t_gyro, t_acc)
    j = np.searchsorted(t, i).clip(1, len(t) - 1)
    j -= i - t[j - 1] <= t[j] - i
    dt = np.abs(i - t[j])
    ok = (i >= t[0]) & (i <= t[-1]) & (dt <= 2_000_000)
    if not ok.any():
        raise ValueError("No log-time matches within 2 ms")
    ii = i[ok]
    w, a, u, b = w[ok], a[ok], u[j[ok]], b[j[ok]]
    nw, nu = np.linalg.norm(w, axis=1), np.linalg.norm(u, axis=1)
    quiet = (nw < 0.05) & (nu < 0.05) & (ii - ii[0] < 1_000_000_000)
    moving = nu > 0.2
    out = dict(
        pairs=len(ii),
        missed=int((~ok).sum()),
        first_second_quiet=int(quiet.sum()),
        moving=int(moving.sum()),
        abs_pair_ms_p95=float(np.percentile(dt[ok], 95) / 1e6),
        torso_gyro_rms_moving=_rms(u[moving]),
        lidar_gyro_rms_moving=_rms(w[moving]),
        torso_excitation_rms=None,
        hypotheses={},
    )
    if moving.sum() >= 3:
        x = u[moving]
        out["torso_excitation_rms"] = (
            np.linalg.svd(x - x.mean(axis=0), compute_uv=False) / np.sqrt(len(x))
        ).tolist()
    for name, r in rotations().items():
        angle = None
        if quiet.sum() >= 20:
            av = r @ np.median(a[quiet], axis=0)
            bv = np.median(b[quiet], axis=0)
            if min(np.linalg.norm(av), np.linalg.norm(bv)) > 1e-6:
                angle = float(
                    np.degrees(np.arctan2(np.linalg.norm(np.cross(av, bv)), av @ bv))
                )
        residual = w[moving] @ r.T - u[moving]
        out["hypotheses"][name] = dict(
            quiet_angle_deg=angle,
            moving_error_rms=_rms(residual),
            moving_error_p95=float(np.percentile(np.linalg.norm(residual, axis=1), 95))
            if len(residual)
            else None,
        )
    return out


if __name__ == "__main__":
    # Same rotation expressed independently as a gravity-vector check.
    r = rotations()["head_urdf"]
    np.testing.assert_allclose(
        r.T @ [0, 0, 1], [-0.592375893, 0.000051811, -0.805661715], atol=1e-8
    )
    times = np.arange(2000, dtype=np.int64) * 1000000 + 1800000000000000001
    gyro = np.zeros((2000, 3))
    gyro[1000:] = np.random.default_rng(1).normal(size=(1000, 3))
    acc = np.tile([0.0, 0.0, 1.0], (2000, 1))
    result = compare(times[::5], gyro[::5] @ r, acc[::5] @ r, times, gyro, 9.81 * acc)
    row = result["hypotheses"]["head_urdf"]
    if (
        result["moving"] < 190
        or row["quiet_angle_deg"] > 1e-10
        or row["moving_error_rms"] > 1e-10
    ):
        raise AssertionError(result)
    print("AXES_SYNTHETIC_OK")
