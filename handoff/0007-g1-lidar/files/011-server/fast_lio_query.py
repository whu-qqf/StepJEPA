"""Offline 50 Hz queries on saved 009 ROWs. Two separate clocks, no ROS.

Header differences are used for strapdown integration. Log times only model
what is available, and approximate alignment of headerless LowState samples.
"""

import numpy as np

if __package__:
    from .fast_lio_archive import pct, read_rows
    from .fast_lio_input import MS, _time
else:
    from fast_lio_archive import pct, read_rows
    from fast_lio_input import MS, _time


def norm(v):
    return np.linalg.norm(v, axis=-1)


def apply(r, v):
    return (r @ np.asarray(v)[..., None])[..., 0]


def skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), axis=-1).reshape(x.shape + (3, 3))


def rot(v):
    theta = norm(v)[..., None, None] / np.pi
    k = skew(v)
    return np.eye(3) + np.sinc(theta) * k + 0.5 * np.sinc(theta / 2) ** 2 * (k @ k)


def quat(q):
    q = q / norm(q)[:, None]
    k = skew(q[:, :3])
    return np.eye(3) + 2 * (q[:, 3, None, None] * k + k @ k)


def vectors(x, n):
    x = np.asarray(x, dtype=float)
    if x.shape != (n, 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite N by 3")
    return x


def integrate(ih, w, a, start, stop, rows):
    """Midpoint rule including a partial first interval, ending on IMU ticks."""
    left = np.searchsorted(ih, start, side="right") - 1
    if (left < 0).any() or (ih[stop] < start).any() or not len(stop):
        raise ValueError("Missing IMU bracket")
    v = rows[:, 11:14].copy()
    R = quat(rows[:, 14:18])
    largest = np.zeros(len(v), dtype=np.int64)
    for n in range(int(max(stop - left))):
        use = np.flatnonzero(left + n < stop)
        p = left[use] + n
        q = p + 1
        gap = ih[q] - ih[p]
        largest[use] = np.maximum(largest[use], gap)
        dt = (ih[q] - np.maximum(ih[p], start[use]))[:, None]
        f = 0.5 * dt / gap[:, None]
        dt = dt * 1e-9
        r = rows[use]
        omega = w[q] + f * (w[p] - w[q]) - r[:, 18:21]
        acc = (a[q] + f * (a[p] - a[q])) * r[:, 7:8] - r[:, 21:24]
        half = rot(omega * dt * 0.5)
        mid = R[use] @ half
        v[use] += (apply(mid, acc) + r[:, 24:27]) * dt
        R[use] = mid @ half
    if not np.isfinite(v).all() or not np.isfinite(R).all():
        raise ValueError("Nonfinite propagation")
    return v, R, largest


def query(meta, path, gyro, acc):
    x = read_rows(path, meta)
    ih, il, end, cl = (_time(meta[key]) for key in ("ih", "il", "end", "cl"))
    w, a = vectors(gyro, len(ih)), vectors(acc, len(ih))
    if (
        len(il) != len(ih)
        or len(end) != len(cl)
        or end[-1] > ih[-1]
        or not 0.8 < np.median(norm(a[:200])) < 1.2
    ):
        raise ValueError("Check original I acceleration and clocks")
    k = x[:, 0].astype(int)
    ready = np.maximum(cl, il[np.searchsorted(ih, end)])
    finish = np.empty(len(x), dtype=np.int64)
    last = 0
    for j, n in enumerate(k):
        last = max(last, int(ready[n])) + int(np.ceil(x[j, 2] * MS))
        finish[j] = last
    first = meta["stats"]["frames"] - meta["stats"]["covered"]
    ticks = np.arange(ready[first], min(cl[-1], il[-1]) + 1, 20 * MS, dtype=np.int64)
    ix = np.searchsorted(finish, ticks, side="right") - 1
    live = ix >= 0
    t = ticks[live]
    j = ix[live]
    h = np.searchsorted(il, t, side="right") - 1
    anchor = end[k[j]]
    if (h < 0).any() or (il[h] > t).any() or (finish[j] > t).any():
        raise ValueError("Invalid scheduling")
    v, R, gap = integrate(ih, w, a, anchor, h, x[j])
    rows = x[j]
    held = rows[:, 11:14]
    delta = norm(v - held)
    span = ih[h] - anchor
    out = dict(
        queries=len(ticks),
        available=len(t),
        startup=int((~live).sum()),
        gap_gt_10=int((gap > 10 * MS).sum()),
        gap_gt_20=int((gap > 20 * MS).sum()),
        span_ms=pct(span / MS),
        since_imu_log_ms=pct((t - il[h]) / MS),
        propagated_speed=pct(norm(v)),
        prop_minus_hold=pct(delta),
    )
    # Compare new and old anchors at exactly the same endpoint.
    changed = np.flatnonzero(np.diff(j) > 0) + 1
    if len(changed):
        old = j[changed - 1]
        prior = integrate(ih, w, a, end[k[old]], h[changed], x[old])[0]
        jump = norm(v[changed] - prior)
        m = int(jump.argmax())
        out.update(
            changes=len(changed),
            anchor_change=pct(jump),
            max_change_scan=int(k[j[changed[m]]]),
        )
    for name, mask in [("long", gap > 10 * MS), ("short", gap <= 10 * MS)]:
        out[name] = dict(
            n=int(mask.sum()),
            prop_minus_hold=pct(delta[mask]),
            span_ms=pct(span[mask] / MS),
        )
    peak = int(np.argmax(x[:, 6]))
    for name, center in [("first", k[0]), ("peak", k[peak])]:
        mask = abs(k - center) <= 2
        out[name] = dict(
            scan=int(center),
            points=x[mask, 4].tolist(),
            residual_m=x[mask, 5].tolist(),
            correction=x[mask, 6].tolist(),
            speed=norm(x[mask, 11:14]).tolist(),
        )
    return out, dict(
        t=t,
        imu_log=il[h],
        imu_header=ih[h],
        v=v,
        R=R,
        held=held,
        gap=gap,
        scan=k[j],
        gyro=w[h] - rows[:, 18:21],
    )


def convert(v, R, q, dq, gyro, mount, xyz):
    """Pinned D XML waist yaw/roll/pitch, IMU rigid with torso."""
    Z, X, Y = np.eye(3)[[2, 0, 1]]
    rz = rot(q[:, 0:1] * Z)
    rx = rz @ rot(q[:, 1:2] * X)
    rt = rx @ rot(q[:, 2:3] * Y)
    ri = rt @ mount
    arm = apply(rt, xyz)
    p = apply(rz, [-0.0039635, 0, 0.044]) + arm
    rel = dq[:, 0:1] * np.cross(Z, p) + np.cross(
        dq[:, 1:2] * apply(rz, X) + dq[:, 2:3] * apply(rx, Y), arm
    )
    vi = apply(ri, apply(R.swapaxes(1, 2), v))
    vc = vi - rel - np.cross(gyro, p - [0, 0, -0.07605])
    return vc, vi, rel


def gyro_residual(w, q, dq, gyro, mount):
    Z, X, Y = np.eye(3)[[2, 0, 1]]
    rz = rot(q[:, 0:1] * Z)
    rx = rz @ rot(q[:, 1:2] * X)
    rt = rx @ rot(q[:, 2:3] * Y)
    predicted = (
        gyro + dq[:, 0:1] * Z + dq[:, 1:2] * apply(rz, X) + dq[:, 2:3] * apply(rx, Y)
    )
    return norm(apply(rt @ mount, w) - predicted)


def body_compare(state, body_log_ns, q, dq, gyro):
    """Causal latest LowState proxy at or before the shifted I log time."""
    b = _time(body_log_ns)
    fields = [vectors(x, len(b)) for x in (q, dq, gyro)]
    H = rot(np.array([0, 0.593412, 0]))
    flip = H @ np.diag([1, -1, -1])
    U = H @ rot(np.array([0, 0, 3.1415])) @ rot(np.array([0, 3.101, 0]))
    # Proxies only. Assume the old Lk origin and T axes for this sensitivity test.
    L = np.array([0.053498, 0.012898, 0.310516])
    T = np.array([-0.011, -0.02329, 0.04412])
    mount = L - flip @ T
    out = {}
    for shift in (0, -5, 5):
        target = state["imu_log"] + shift * MS
        cutoff = np.minimum(target, state["t"])
        idx = np.searchsorted(b, cutoff, side="right") - 1
        ok = (idx >= 0) & (cutoff - b[idx] <= 5 * MS)
        if not ok.any():
            raise ValueError("No LowState pairs")
        z = idx[ok]
        Q, D, G = [x[z] for x in fields]
        v, R = state["v"][ok], state["R"][ok]
        vc, vi, rel = convert(v, R, Q, D, G, flip, mount)
        closure = gyro_residual(state["gyro"][ok], Q, D, G, flip)
        if shift == 0:
            base = vc
            valid = ok
            alt = convert(v, R, Q, D, G, U, L - U @ T)[0]
            nominal = convert(
                v, R, Q, D, G, flip, np.array([0.0002835, 0.00003, 0.41618]) - flip @ T
            )[0]
            quiet = (
                (norm(G) < 0.05) & (norm(D) < 0.05) & (norm(state["gyro"][ok]) < 0.05)
            )
            out.update(
                n=len(z),
                unpaired=int((~ok).sum()),
                log_gap_ms=pct((cutoff[ok] - b[z]) / MS),
                gyro_residual=pct(closure),
                gyro_residual_alt=pct(gyro_residual(state["gyro"][ok], Q, D, G, U)),
                pelvis_speed=pct(norm(vc)),
                pelvis_vx=pct(vc[:, 0]),
                waist_term=pct(norm(rel)),
                all_compensation=pct(norm(vc - vi)),
                rotation_alt_delta=pct(norm(vc - alt)),
                position_alt_delta=pct(norm(vc - nominal)),
                low_rate_n=int(quiet.sum()),
                low_rate_speed=pct(norm(vc[quiet])),
            )
            for name, mask in [
                ("long", state["gap"][ok] > 10 * MS),
                ("short", state["gap"][ok] <= 10 * MS),
            ]:
                out[name] = dict(n=int(mask.sum()), speed=pct(norm(vc[mask])))
        else:
            common = ok & valid
            out[f"shift_{shift}ms"] = dict(
                paired=int(common.sum()),
                gyro_residual=pct(closure),
                clipped_to_query=int((target > state["t"]).sum()),
                diff=pct(norm(vc[valid[ok]] - base[ok[valid]])),
            )
    return out


def synthetic_check(path, scene):
    import tempfile
    from pathlib import Path

    if __package__:
        from .fast_lio_archive import motion, synthetic
    else:
        from fast_lio_archive import motion, synthetic
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "control.bin"
        meta = synthetic(f, scene)
        d = np.fromfile(f, dtype="<f8", count=7 * len(meta["ih"]), offset=12).reshape(
            -1, 7
        )
    out, s = query(meta, path, d[:, 1:4], d[:, 4:7])
    truth = np.zeros_like(s["v"])
    truth[:, 0] = motion(s["imu_header"] * 1e-9)[1]
    out["held_error"] = pct(norm(s["held"] - truth))
    out["prop_error"] = pct(norm(s["v"] - truth))
    for tag, mask in [("long", s["gap"] > 10 * MS), ("short", s["gap"] <= 10 * MS)]:
        out[tag]["prop_error"] = pct(norm(s["v"][mask] - truth[mask]))
    return out


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) != 3 or sys.argv[1] not in ("planes", "corners"):
        raise SystemExit("planes|corners ROW_FILE")
    out = synthetic_check(sys.argv[2], sys.argv[1])
    print(json.dumps(out, allow_nan=False, indent=2))
