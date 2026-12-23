"""Offline diagnostics only. Input is an existing 010 ROW file and 011 arrays."""

import numpy as np
from fast_lio_query import (
    MS,
    apply,
    convert,
    integrate,
    norm,
    pct,
    quat,
    query,
    read_rows,
    rot,
    vectors,
    _time,
)


def predict(ih, w, a, x, y, origin):
    # Match 010's double-relative-second C++ timestamps, including equality.
    ts = (ih - origin) * 1e-9
    lo = np.searchsorted(ts, x[:, 1], side="right") - 1
    hi = np.searchsorted(ts, y[:, 1], side="right") - 1
    if (lo < 0).any() or (hi <= lo).any() or (hi + 1 >= len(ih)).any():
        raise ValueError("IMU coverage")
    v = x[:, 11:14].copy()
    R = quat(x[:, 14:18])
    for k in range(int(max(hi - lo))):
        m = np.flatnonzero(lo + k < hi)
        i = lo[m] + k
        dt = (ts[i + 1] - np.maximum(ts[i], x[m, 1]))[:, None]
        acc = (a[i] + a[i + 1]) * 0.5 * x[m, 7:8] - x[m, 21:24]
        omega = (w[i] + w[i + 1]) * 0.5 - x[m, 18:21]
        v[m] += (apply(R[m], acc) + x[m, 24:27]) * dt
        R[m] = R[m] @ rot(omega * dt)
    # Reuse the last pair average from the inner loop up to scan end.
    tail = (y[:, 1] - ts[hi])[:, None]
    acc = (a[hi - 1] + a[hi]) * 0.5 * x[:, 7:8] - x[:, 21:24]
    v += (apply(R, acc) + x[:, 24:27]) * tail
    return v, hi, tail


def scans(meta, path, gyro, acc):
    out, s = query(meta, path, gyro, acc)
    rows = read_rows(path, meta)
    ih = meta["ih"]
    w, a = [vectors(u, len(ih)) for u in (gyro, acc)]
    j = np.flatnonzero(np.diff(s["scan"]) > 0) + 1
    k = s["scan"][j]
    if not np.all(s["scan"][j - 1] == k - 1):
        raise ValueError("Skipped scan. Do not mix several updates.")
    y = rows[k - int(rows[0, 0])]
    x = rows[k - int(rows[0, 0]) - 1]
    prior, hi, tail = predict(ih, w, a, x, y, meta["origin"])
    correction = y[:, 11:14] - prior
    check = np.abs(norm(correction) - y[:, 6])
    stats = dict(n=len(k), correction_norm_check=pct(check))
    if max(check) > 1e-6:
        stats.update(
            failed_scan=int(k[check.argmax()]), over_1e_6=int(sum(check > 1e-6))
        )
        return stats
    begin = meta["end"][k - 1]
    h = np.searchsorted(ih, s["imu_header"][j])
    old = integrate(ih, w, a, begin, h, x)[0]
    total = s["v"][j] - old
    np.testing.assert_allclose(
        pct(norm(total)), out["anchor_change"], atol=1e-9, rtol=0
    )
    # Integrate the old anchor to the final IMU tick before the new scan end.
    # Complete the partial interval with the 011 midpoint rule. This is an
    # offline comparison: the right bracket is available by the query tick.
    vm, R, _ = integrate(ih, w, a, begin, hi, x)
    native_acc = (a[hi - 1] + a[hi]) * 0.5 * x[:, 7:8] - x[:, 21:24]
    # Separate the choice of last acceleration, keeping mid-start R fixed.
    dt = tail
    frac = 0.5 * dt / ((ih[hi + 1] - ih[hi])[:, None] * 1e-9)
    wm = w[hi] + frac * (w[hi + 1] - w[hi]) - x[:, 18:21]
    am = (a[hi] + frac * (a[hi + 1] - a[hi])) * x[:, 7:8] - x[:, 21:24]
    mid = vm + (apply(R @ rot(0.5 * wm * dt), am) + x[:, 24:27]) * dt
    same_tail = vm + (apply(R, native_acc) + x[:, 24:27]) * dt
    parts = dict(
        earlier=prior - same_tail,
        tail=same_tail - mid,
        correction=correction,
        after=(s["v"][j] - y[:, 11:14]) - (old - mid),
    )
    np.testing.assert_allclose(sum(parts.values()), total, rtol=0, atol=1e-10)
    lengths = {name: norm(v) for name, v in parts.items()}
    lengths.update(
        total=norm(total),
        tail_ms=tail[:, 0] * 1e3,
        bracket_ms=(ih[hi + 1] - ih[hi]) / MS,
        after_ms=(ih[h] - meta["end"][k]) / MS,
    )
    stats["percentiles"] = {name: pct(v) for name, v in lengths.items()}
    stats["top"] = []
    for z in np.argsort(norm(total))[-5:][::-1]:
        axis = total[z] / max(1e-15, norm(total[z]))
        stats["top"].append(
            dict(
                scan=int(k[z]),
                magnitudes={name: float(v[z]) for name, v in lengths.items()},
                signed_along_total={
                    name: float(v[z] @ axis) for name, v in parts.items()
                },
            )
        )
    return stats


def body(s, log, q, dq, gyro):
    t = _time(log)
    fields = [vectors(x, len(t)) for x in (q, dq, gyro)]
    flip = rot(np.array([0, 0.593412, 0])) @ np.diag([1, -1, -1])
    mount = np.array([0.053498, 0.012898, 0.310516]) - flip @ [
        -0.011,
        -0.02329,
        0.04412,
    ]
    target = s["imu_log"]
    i = np.searchsorted(t, target, side="right") - 1
    j = np.searchsorted(t, target - 5 * MS, side="right") - 1
    m = (j >= 0) & (target - t[i] <= 5 * MS) & (target - 5 * MS - t[j] <= 5 * MS)
    i, j = i[m], j[m]
    if len(i) == 0:
        raise ValueError("No paired samples")

    def velocity(a, b, c):
        return convert(
            s["v"][m], s["R"][m], fields[0][a], fields[1][b], fields[2][c], flip, mount
        )[0]

    ref = velocity(i, i, i)
    deltas = [velocity(j, i, i) - ref, velocity(i, j, i) - ref, velocity(i, i, j) - ref]
    total = velocity(j, j, j) - ref
    return dict(
        n=len(i),
        actual_delta_ms=pct((t[i] - t[j]) / MS),
        q_only=pct(norm(deltas[0])),
        dq_only=pct(norm(deltas[1])),
        gyro_only=pct(norm(deltas[2])),
        all_three=pct(norm(total)),
        interaction=pct(norm(total - sum(deltas))),
    )


if __name__ == "__main__":
    import json
    import sys
    import tempfile
    from pathlib import Path
    from fast_lio_archive import synthetic

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "control.bin"
        name, path = sys.argv[1:]
        if name not in ("planes", "corners"):
            raise ValueError("planes|corners ROW_FILE")
        meta = synthetic(f, name)
        d = np.fromfile(f, dtype="<f8", count=7 * len(meta["ih"]), offset=12).reshape(
            -1, 7
        )
        result = scans(meta, path, d[:, 1:4], d[:, 4:7])
        print(json.dumps(result, allow_nan=False, indent=2))
        if "top" not in result:
            raise SystemExit("Native prior mismatch")
