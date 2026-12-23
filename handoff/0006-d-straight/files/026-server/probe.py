"""Offline measurements on the 024/025 synthetic fixture only. No live endpoints."""

import argparse
import hashlib
import json
import itertools
from pathlib import Path
import time

import numpy as np

from deploy.telemetry.schema import DT, HZ, CAP
from deploy.telemetry.store import Archive, Session

SOURCE = "c5aa48eb9a789aca22df881270ab53d78e97987f1a58e1d10f8597b6bed575a1"
now = time.monotonic_ns


def require(condition, label):
    if not condition:
        raise ValueError(label)


def ms(values):
    return (np.percentile(values, [50, 95, 99, 100]) / 1e6).tolist()


def stress(dest, seconds):
    # Independent full-size pseudorandom slots. Use no transport or model library.
    require(1 <= seconds <= 180, "duration 1..180 s")
    rng = np.random.default_rng(26)
    data = {}
    for k, dtype in DT.items():
        # Rotate over more than one DEFLATE history window even for small slots.
        n = 1 + 32768 // dtype.itemsize
        pool = np.frombuffer(rng.bytes(n * dtype.itemsize), dtype, n)
        data[k] = itertools.cycle(
            [
                {
                    f: (
                        row[f].item()
                        if dtype[f].kind == "V" and not dtype[f].shape
                        else row[f]
                    )
                    for f in dtype.names[2:]
                }
                for row in pool
            ]
        )
    schedule = [
        [k for k, hz in HZ.items() for _ in range((i + 1) * hz // 500 - i * hz // 500)]
        for i in range(500)
    ]
    session = Session(dest, {"benchmark": "full-slot-026"}, seconds)
    t0 = now()
    times, work = [], []
    ok = False
    try:
        for i in range(500 * seconds):
            ahead = t0 + 2000000 * i - now()
            if ahead > 0:
                time.sleep(ahead / 1e9)
            times.append(now())
            for k in schedule[i % 500]:
                session.rings[k].emit(next(data[k]))
            work.append(now() - times[-1])
        emit_s = (now() - t0) / 1e9
        ok = True
    finally:
        session.finish(ok)
        session.offline_wait()
    a = Archive(dest)
    c = a.check()
    stats = a.end["stats"]
    target = {k: hz * seconds for k, hz in HZ.items()}
    interval = np.diff(times)
    report = dict(
        expected=target,
        check=c,
        stats=stats,
        capacity=CAP,
        input_Bps=sum(HZ[k] * DT[k].itemsize for k in HZ),
        producer_s=emit_s,
        writer_s=a.end["writer_s"],
        writer_cpu_s=a.end["writer_cpu_s"],
        compressed_MBps=sum(s["bytes"] for s in stats.values())
        / a.end["writer_s"]
        / 1e6,
        cost_ms=ms(work),
        interval_ms=ms(interval),
        cost_over_2ms=int(np.count_nonzero(np.array(work) > 2000000)),
        interval_over_3ms=int(np.count_nonzero(interval > 3000000)),
    )
    print(json.dumps(report, allow_nan=False), flush=True)
    require(c["complete"] and c["counts"] == target, "lost or rejected rows")


def fingerprint(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def profile(archive, bundle, device, reference):
    import torch
    from deploy.telemetry.capture import D, verify_bundle
    from deploy.stepjepa.fast_runtime import FastStepJEPARuntime

    torch.set_num_threads(1)
    verify_bundle(bundle)
    a = Archive(archive)
    meta = a.session["meta"]
    require(
        meta.get("fixture") is True
        and meta["command_source"] == SOURCE
        and meta["model"] == D
        and meta["backend"] == "cpu"
        and meta["delay"] == 0,
        "expected 024 or 025 synthetic CPU archive",
    )
    require(a.check()["complete"], "archive failed check")
    rows = [x for x in a.rows("model") if x["seq"]]
    require([int(x["seq"]) for x in rows] == list(range(3403, 7101)), "seq range")
    selected = {3403, 6853, 7058, 7059, 7060}
    fields = (
        "depth",
        "intrinsic",
        "rotation",
        "translation",
        "affine",
        "state",
        "coarse",
        "states",
        "fpm_input",
        "feet_body",
        "height",
        "support",
        "actor",
    )
    anchors = {}
    for r in rows:
        if int(r["seq"]) in selected:
            anchors[str(int(r["seq"]))] = dict(
                hashes={k: fingerprint(r[k]) for k in fields},
                action=r["action"].tolist(),
            )
    result = dict(device=device, source=SOURCE, anchors=anchors)
    if reference:
        ref = json.loads(reference.read_text())
        require(ref["source"] == SOURCE and ref["device"] == "cpu", "reference")
        result["anchor_comparison"] = {}
        for seq, v in anchors.items():
            other = ref["anchors"][seq]
            delta = np.abs(np.array(v["action"]) - other["action"])
            result["anchor_comparison"][seq] = dict(
                differing_hashes=[
                    k for k in fields if v["hashes"][k] != other["hashes"][k]
                ],
                action_max_abs=float(delta.max()),
                target_max_deg=float(np.rad2deg(0.25 * delta.max())),
            )
        del result["anchors"]
    rt = FastStepJEPARuntime(bundle, device=device)
    with torch.inference_mode():
        rt.warmup()
        result["graph"] = rt._graph is not None
        require(device == "cpu" or result["graph"], "CUDA Graph unavailable")
        if device == "cpu":
            # Time only each module's forward call on the same stored inputs.
            elapsed = dict(bev=[], fpm=[], actor=[])
            for n, r in enumerate(rows[-256:-120]):
                for k, fn, inputs in (
                    ("bev", rt.reconstructor, ("coarse", "states")),
                    ("fpm", rt.foothold, ("fpm_input",)),
                    ("actor", rt.actor, ("actor",)),
                ):
                    x = [torch.from_numpy(r[f].copy()[None]) for f in inputs]
                    t = now()
                    y = fn(*x)
                    dt = now() - t
                    if n >= 8:
                        elapsed[k].append(dt)
                    del y
            result["forward_ms_128"] = {k: ms(v) for k, v in elapsed.items()}
        # Rebuild rolling frames from recorded inputs, keeping recorded previous actions.
        stats = {}
        costs = []
        last = None
        for r in rows:
            if r["epoch"] != last:
                rt.reset()
                last = r["epoch"]
            x = [
                r[k].copy()
                for k in (
                    "depth",
                    "state",
                    "fpm",
                    "intrinsic",
                    "rotation",
                    "translation",
                    "affine",
                )
            ]
            start = now()
            y = rt.step(*x)
            costs.append(now() - start)
            for k, key, atol in (
                ("height", "height", 1e-4),
                ("support", "support_probability", 1e-4),
                ("feet_body", "feet_body", 1e-5),
                ("actor", "actor_observation", 1e-4),
                ("action", "action", 1e-5),
            ):
                data = y[key].numpy()
                require(data.shape == r[k].shape and np.isfinite(data).all(), k)
                err = float(np.max(np.abs(data - r[k])))
                d = stats.setdefault(k, dict(atol=atol, max_abs=0.0, bad=0, first=None))
                d["max_abs"] = max(err, d["max_abs"])
                if err > atol:
                    d["bad"] += 1
                    d["first"] = d["first"] or int(r["seq"])
        result.update(
            step_ms=ms(costs),
            frames=len(costs),
            vs_cpu=stats,
            step_over_20ms=int(np.count_nonzero(np.array(costs) > 20000000)),
        )
    print(json.dumps(result, allow_nan=False), flush=True)
    require(
        device != "cpu" or not any(d["bad"] for d in stats.values()), "CPU mismatch"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("stress")
    s.add_argument("dest", type=Path)
    s.add_argument("--seconds", type=int, default=60)
    q = sub.add_parser("profile")
    q.add_argument("archive", type=Path)
    q.add_argument("bundle", type=Path)
    q.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    q.add_argument("--ref", type=Path)
    args = p.parse_args()
    if args.mode == "stress":
        stress(args.dest, args.seconds)
    else:
        profile(args.archive, args.bundle, args.device, args.ref)
