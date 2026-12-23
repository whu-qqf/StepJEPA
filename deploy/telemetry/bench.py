"""Paced CPU transport benchmark. Independent of live I/O and the virtual-clock fixture."""

import argparse
from pathlib import Path
import json
import resource
import time
import numpy as np
from .store import Archive, Session, DT


def describe(ns):
    return np.round(np.percentile(ns, [50, 95, 99, 100]) / 1e6, 6).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--seconds", type=int, default=5)
    args = p.parse_args()
    rng = np.random.default_rng(23)
    names = ["native", "model", "receiver", "camera", "camera_cdr"]
    values = {}
    for k in names:
        row = np.frombuffer(rng.bytes(DT[k].itemsize), DT[k], 1)[0]
        values[k] = {
            f: row[f].item() if row[f].dtype.kind == "V" else row[f]
            for f in DT[k].names[2:]
        }
    results = {}
    for enabled in (False, True):
        if enabled:
            s = Session(args.dest, dict(benchmark=True), args.seconds, names)
        samples = {k: [] for k in (50, 500)}
        start = time.monotonic_ns()
        cpu = time.process_time()
        for i in range(args.seconds * 500):
            deadline = start + 2_000_000 * i
            delay = deadline - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay * 1e-9)
            t = time.monotonic_ns()
            if enabled:
                for k in ("native", "receiver", "native", "native"):
                    s.rings[k].emit(values[k])
                if i * 60 // 500 != (i - 1) * 60 // 500:
                    for k in ("camera", "camera_cdr", "camera_cdr"):
                        s.rings[k].emit(values[k])
            if i % 10 == 0:
                a = time.monotonic_ns()
                if enabled:
                    s.rings["model"].emit(values["model"])
                samples[50].append((a, time.monotonic_ns() - a))
            samples[500].append((t, time.monotonic_ns() - t))
        r = results[str(enabled)] = dict(parent_cpu_s=time.process_time() - cpu)
        for hz, seq in samples.items():
            t, cost = np.array(seq).T
            r[hz] = dict(
                interval_ms=describe(np.diff(t)),
                cost_ms=describe(cost),
                over_budget=int(np.sum(cost > 1e9 / hz)),
                long_intervals=int(np.sum(np.diff(t) > 1e9 / hz)),
                over_150pct=int(np.sum(np.diff(t) > 1.5e9 / hz)),
            )
        if enabled:
            s.finish()
            s.offline_wait()
            a = Archive(args.dest)
            check = a.check()
            stats = a.end["stats"]
            r.update(
                check=check,
                stats=stats,
                MBps=sum(v["bytes"] for v in stats.values()) / a.end["writer_s"] / 1e6,
                peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                writer_cpu_s=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime,
                writer_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            )
    print(json.dumps(results))
    if not check["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
