"""Read-only analysis of two V streams and optional FAST ROWs. No ROS."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from fast_lio_archive import read_rows, MS, pct, synthetic, motion, pack, LAYOUT
from fast_lio_query import query, norm, apply, quat, rot, convert


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path, meta, direct):
    data = []
    end = meta["end"]
    done = 0
    with Path(path).open() as f:
        for line in f:
            if line.startswith("V "):
                data.append([float(z) for z in line.split()[1:]])
            if line.strip() == f"END {len(end)}":
                done += 1
    x = np.asarray(data)
    check(
        done == 1 and x.ndim == 2 and x.shape[1] == 13 and np.isfinite(x).all(),
        "invalid V file",
    )
    check(np.allclose(norm(x[:, 6:10]), 1, rtol=0, atol=1e-4), "rotation")
    check(
        np.all(x[:, 0:2] == np.floor(x[:, 0:2])) and (x[:, 0:2] >= 0).all(),
        "noninteger index",
    )
    scan, imu = x[:, :2].astype(int).T
    update = x[:, 12] >= 0
    k = scan[update]
    ih = meta["ih"]
    check(
        0 < k[0] < len(end) - 1 and np.array_equal(k, np.arange(k[0], len(end))),
        "scan continuity",
    )
    check(np.all(x[update, 10] >= 0), "negative duration")
    check(
        np.all(scan == np.maximum.accumulate(np.where(update, scan, -1))), "causal scan"
    )
    stamp = meta["origin"] + np.rint(x[:, 2] * 1e9).astype(np.int64)
    check(
        np.max(abs(ih[imu[update]] - ih[np.searchsorted(ih, end[k])])) <= 1, "coverage"
    )
    if direct:
        check(np.max(abs(ih[imu] - stamp)) <= 1, "DLIO state stamp")
        check(
            np.array_equal(np.diff(imu), (~update[1:]).astype(int)),
            "missing IMU or correction",
        )
        check(np.all(np.isin(x[update, 12], [0, 1])), "bad convergence flag")
    else:
        check(
            update.all() and (np.diff(stamp) > 0).all() and np.all(stamp <= end[k] + 2),
            "Point-LIO time",
        )
    return x, scan, imu, stamp, update


def sample(meta, ticks, path, direct, cost_ms=None):
    x, scan, imu, stamp, update = rows(path, meta, direct)
    il, cl = meta["il"], meta["cl"]
    # An IMU-only state can appear as soon as its own record AND the last
    # correction are available. A scan cannot be used before its covering IMU.
    ready = np.maximum(il[imu], cl[scan])
    finish = np.empty(len(x), dtype=np.int64)
    last = 0
    for j, r in enumerate(ready):
        cost = x[j, 10] if cost_ms is None else cost_ms
        last = max(last, int(r)) + (int(np.ceil(cost * MS)) if update[j] else 0)
        finish[j] = last
    i = np.searchsorted(finish, ticks, side="right") - 1
    ok = i >= 0
    i = i[ok]
    t = ticks[ok]
    check(len(i) > 1 and (finish[i] <= t).all(), "no causal samples")
    latest = np.searchsorted(il, t, side="right") - 1
    lag = (meta["ih"][latest] - stamp[i]) / MS
    out = dict(
        first_scan=int(scan[0]),
        updates=int(update.sum()),
        core_ms=pct(x[update, 10]),
        planned=len(ticks),
        available=len(t),
        distinct_states=int(len(np.unique(stamp[i]))),
        behind_latest_imu_ms=pct(lag),
        behind_over20=int((lag > 20).sum()),
        speed_mps=pct(norm(x[i, 3:6])),
        change_20ms_mps=pct(norm(np.diff(x[i, 3:6], axis=0))),
    )
    if direct:
        j = np.flatnonzero(update)[1:]
        out.update(
            correction_scan_max=int(scan[j[np.argmax(norm(x[j, 3:6] - x[j - 1, 3:6]))]])
            if len(j)
            else None,
            unconverged=int((x[update, 12] == 0).sum()),
            correction_mps=pct(norm(x[j, 3:6] - x[j - 1, 3:6])),
        )
    else:
        out.update(
            backward_points=int(x[:, 11].sum()), no_matches=int((x[:, 12] == 0).sum())
        )
        out["header_minus_state_ms"] = pct((meta["end"][scan] - stamp) / MS)
    return out, dict(t=t, v=x[i, 3:6], R=quat(x[i, 6:10]), stamp=stamp[i])


def compare(
    meta,
    direct_file,
    point_file,
    fast_file=None,
    gyro=None,
    acc=None,
    body=None,
    truth=None,
):
    ih, il, end, cl = [meta[k] for k in ("ih", "il", "end", "cl")]
    ready = np.maximum(cl, il[np.searchsorted(ih, end)])
    start = meta["stats"]["frames"] - meta["stats"]["covered"]
    ticks = np.arange(ready[start], min(il[-1], cl[-1]) + 1, 20 * MS, dtype=np.int64)
    out, states = {}, {}
    for name, path in [("dlio", direct_file), ("point", point_file)]:
        out[name], states[name] = sample(meta, ticks, path, name == "dlio")
    if fast_file is not None:
        a, f = query(meta, fast_file, gyro, acc)
        out["fast"] = dict(
            updates=len(read_rows(fast_file, meta)),
            available=a["available"],
            planned=a["queries"],
            speed_mps=a["propagated_speed"],
            change_20ms_mps=pct(norm(np.diff(f["v"], axis=0))),
        )
        states["fast"] = dict(t=f["t"], stamp=f["imu_header"], v=f["v"], R=f["R"])
    # Compare local IMU axes. World axes need not coincide across estimators.
    begin = max(s["t"][0] for s in states.values())
    if truth is not None:
        begin = max(begin, 1_000 * MS)
    common = ticks[ticks >= begin]
    check(len(common) > 1, "no common samples")
    local = {}
    for name, s in states.items():
        ix = np.searchsorted(s["t"], common)
        check(np.array_equal(s["t"][ix], common), "missing tick")
        local[name] = apply(s["R"][ix].swapaxes(1, 2), s["v"][ix])
        if truth is not None:
            v = local[name]
            err = norm(v - truth(common * 1e-9))
            if truth(np.array([3.0]))[0, 0] > 0.15:
                for label, left, right in [
                    ("start", 1, 1.5),
                    ("steady", 2, 4),
                    ("brake", 4, 4.5),
                    ("rest", 4.5, 5.9),
                ]:
                    mask = (common >= left * 1e9) & (common < right * 1e9)
                    out[name][label + "_error_mps"] = pct(err[mask])
            out[name].update(
                query_error_mps=pct(err),
                query_p95_ok=bool(pct(err)[2] <= 0.05),
                state_error_mps=pct(norm(v - truth(s["stamp"][ix] * 1e-9))),
                last_half_second_mps=pct(norm(v[common >= common[-1] - 500 * MS])),
                vx_range=[float(v[:, 0].min()), float(v[:, 0].max())],
            )
    out["common_ticks"] = len(common)
    out["imu_axis_differences_mps"] = {
        a + "_" + b: pct(norm(local[a] - local[b]))
        for a in local
        for b in local
        if a < b
    }
    if body is not None:
        check(fast_file is not None, "pairing requires FAST rows")
        # Only compare high-frequency outputs at identical IMU timestamps.
        a, b = states["dlio"], states["fast"]
        ai, bi = [np.searchsorted(s["t"], common) for s in (a, b)]
        stamps = a["stamp"][ai]
        h = np.searchsorted(ih, stamps)
        ts, q, dq, w = map(np.asarray, body)
        check(
            ts.ndim == 1
            and len(ts) > 0
            and ts.dtype == np.int64
            and (np.diff(ts) > 0).all()
            and all(
                z.shape == (len(ts), 3) and np.isfinite(z).all() for z in (q, dq, w)
            ),
            "body layout",
        )
        target = il[h]
        j = np.searchsorted(ts, target, side="right") - 1
        ok = (
            (stamps == b["stamp"][bi])
            & (j >= 0)
            & (target - ts[j] <= 5 * MS)
            & (target <= common)
        )
        mount = rot(np.array([0, 0.593412, 0])) @ np.diag([1, -1, -1])
        arm = np.array([0.053498, 0.012898, 0.310516]) - mount @ [
            -0.011,
            -0.02329,
            0.04412,
        ]
        z = j[ok]
        pair = [
            convert(s["v"][ix[ok]], s["R"][ix[ok]], q[z], dq[z], w[z], mount, arm)[0]
            for s, ix in [(a, ai), (b, bi)]
        ]
        low = (
            (norm(w[z]) < 0.05)
            & (norm(dq[z]) < 0.05)
            & (norm(np.asarray(gyro)[h[ok]]) < 0.05)
        )
        out["paired_pelvis_proxy"] = dict(
            low_angular_n=int(low.sum()),
            low_dlio_mps=pct(norm(pair[0][low])),
            low_fast_mps=pct(norm(pair[1][low])),
            other_dlio_mps=pct(norm(pair[0][~low])),
            other_fast_mps=pct(norm(pair[1][~low])),
            n=len(z),
            dlio_mps=pct(norm(pair[0])),
            fast_mps=pct(norm(pair[1])),
            difference_mps=pct(norm(pair[0] - pair[1])),
        )
    return out


def ramp(t):
    """Half-cosine ramp 1..1.4 s and brake 4..4.4 s."""

    def onset(t):
        u = np.clip(t, 0, 0.4)
        w = np.pi / 0.4
        return np.array(
            [
                0.15 * (u - np.sin(w * u) / w) + 0.30 * np.maximum(t - 0.4, 0),
                0.15 * (1 - np.cos(w * u)),
                0.15 * w * np.sin(w * u),
            ]
        )

    return onset(t - 1) - onset(t - 4)


def straight(path, seed, tilt):
    from types import SimpleNamespace

    h = np.arange(1241, dtype=np.int64) * 5 * MS
    h = h[~np.isin(np.arange(len(h)) % 67, [24, 25])]
    R = rot(np.array([0, 0.593412, 0])) @ np.diag([1, -1, -1]) if tilt else np.eye(3)
    a = np.zeros((len(h), 3))
    a[:, 2] = 1
    a[:, 0] = ramp(h * 1e-9)[2] / 9.81
    a = a @ R

    def clouds():
        rng = np.random.default_rng(seed)
        p = np.zeros(19992, dtype=LAYOUT)
        rows = np.arange(len(p))
        p["time"] = (rows + 1) * 5000
        p["ring"] = rows % 4
        p["intensity"] = 1
        for k in range(60):
            t = k * 100 * MS
            world = rng.uniform(-3, 3, (len(p), 3))
            world[rows, (rows // 3) % 3] = np.where((rows // 9) % 2 == 0, -3, 3)
            world[:, 0] -= ramp((t + p["time"].astype(float)) * 1e-9)[0]
            p["x"], p["y"], p["z"] = (world @ R - [-0.011, -0.02329, 0.04412]).T
            yield (
                t,
                t + 95 * MS,
                SimpleNamespace(data=p, width=len(p), height=1, row_step=p.nbytes),
            )

    return pack(path, clouds(), h, h + 2 * MS, a * 0, a), a, R


def run(binary, source, dest):
    with Path(source).open("rb") as src, Path(dest).open("xb") as dst:
        subprocess.run(
            [str(Path(binary).resolve())],
            stdin=src,
            stdout=dst,
            check=True,
            timeout=1500,
        )


def test(scene, seed, folder, fast):
    folder.mkdir()
    raw = folder / "input.bin"
    if scene in ("planes", "corners"):
        meta = synthetic(raw, scene, seed)
        t = meta["ih"] * 1e-9
        a = np.column_stack([motion(t)[2] / 9.81, t * 0, t * 0 + 1])
        traj = motion
        R = np.eye(3)
    else:
        meta, a, R = straight(raw, seed, scene == "tilt")
        traj = ramp
    d, p, f = [folder / k for k in ("d.txt", "p.txt", "f.txt")]
    run("direct_run", raw, d)
    run("point_run", raw, p)
    if fast:
        run(fast, raw, f)

    def truth(t):
        return np.column_stack([traj(t)[1], t * 0, t * 0]) @ R

    result = compare(meta, d, p, f if fast else None, a * 0, a, truth=truth)
    for name in ["dlio", "point"] + (["fast"] if fast else []):
        row = result[name]
        check(
            row["updates"] == (54 if name == "dlio" else 57)
            and row["vx_range"][1] > 0.15,
            "smoke motion",
        )
        if traj == motion:
            check(row["vx_range"][0] < -0.15, "reverse")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=("planes", "corners", "ramp", "tilt"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--fast", type=Path)
    args = parser.parse_args()
    result = test(args.scene, args.seed, args.folder, args.fast)
    print(json.dumps(result, allow_nan=False, indent=2))
