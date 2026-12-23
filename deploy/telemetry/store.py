"""Process-local SPSC endpoints. Writer is an independent, CPU-only subprocess."""

import ctypes as ct
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
from .schema import DT, HZ, CAP, HEADER

ENV = "STEPJEPA_D_TAP_V1"
_atomic = ct.CDLL("libatomic.so.1")
_load = _atomic.__atomic_load_8
_load.argtypes = [ct.c_void_p, ct.c_int]
_load.restype = ct.c_uint64
_store = _atomic.__atomic_store_8
_store.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_int]
_store.restype = None
fields = "produced queued drained dropped rejected peak".split()


def budget(seconds):
    if not 0 < seconds < 86400:
        raise ValueError("invalid expected recording time")
    rates = {k: HZ[k] * d.itemsize for k, d in DT.items()}
    return dict(
        bytes_per_s=rates,
        total_Bps=sum(rates.values()),
        shared_bytes=sum(HEADER + CAP[k] * d.itemsize for k, d in DT.items()),
        required_free=int(sum(rates.values()) * seconds * 1.2) + 256 * 2**20,
    )


class Ring:
    def __init__(self, root, name, capacity=0):
        with (Path(root) / name).open("x+b" if capacity else "r+b") as f:
            if capacity:
                os.posix_fallocate(f.fileno(), 0, HEADER + capacity * DT[name].itemsize)
            self.mm = mmap.mmap(
                f.fileno(),
                0,
                flags=mmap.MAP_SHARED | getattr(mmap, "MAP_POPULATE", 0x8000),
            )
        self.count = np.ndarray(8, "u8", self.mm)
        self.rows = np.frombuffer(self.mm, DT[name], offset=HEADER)
        self.ptr = self.count.ctypes.data

    def read(self, index):
        return _load(self.ptr + 8 * index, 2)  # acquire

    def publish(self, index, value):
        _store(self.ptr + 8 * index, int(value), 3)  # release

    def emit(self, values, ns=None):
        c = self.count
        c[0] += 1
        w = int(c[1])
        depth = w - self.read(2)
        if depth >= len(self.rows):
            c[3] += 1
            return 0
        row = self.rows[w % len(self.rows)]
        try:
            row["id"], row["ns"] = c[0], time.monotonic_ns() if ns is None else ns
            for key, val in values.items():
                d = row.dtype[key]
                if d.kind in "SV" and not d.shape and len(val) > d.itemsize:
                    raise ValueError(key)
                row[key] = val
            if len(values) != len(row.dtype.names) - 2:
                raise ValueError("incomplete slot")
        except Exception:
            c[4] += 1
            return 0
        c[5] = max(depth + 1, int(c[5]))
        self.publish(1, w + 1)
        return int(c[0])


def attach(root, names):
    return {k: Ring(root, k) for k in names}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def commit(path, data):
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dump(path, data):
    commit(path, json.dumps(data, allow_nan=False, sort_keys=True).encode())


class Session:
    """Start before any producer. finish() only signals, never waits for a flush."""

    def __init__(self, dest, meta, seconds, names=None, *, slow=0, capacity=None):
        self.dest = Path(dest).absolute()
        names = list(names or DT)
        plan = budget(seconds)
        if shutil.disk_usage(self.dest.parent).free < plan["required_free"]:
            raise OSError(f"insufficient space: {plan}")
        if shutil.disk_usage("/dev/shm").free < plan["shared_bytes"] + 2**24:
            raise OSError("insufficient shared memory")
        self.dest.mkdir(mode=0o700)
        self.root = Path(tempfile.mkdtemp(prefix="sjtrace-", dir="/dev/shm"))
        try:
            self.rings = {
                k: Ring(self.root, k, (capacity or {}).get(k, CAP[k])) for k in names
            }
            dump(
                self.dest / "session.json",
                dict(
                    schema=1,
                    meta=meta,
                    plan=plan,
                    streams=names,
                    dtype={k: DT[k].descr for k in names},
                ),
            )
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "deploy.telemetry.store",
                    str(self.dest),
                    str(self.root),
                    str(os.getpid()),
                    str(slow),
                ],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 10
            while not self.rings[names[0]].read(7):
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("writer startup failed")
                time.sleep(0.01)
        except BaseException:
            if hasattr(self, "proc"):
                self.proc.terminate()
            shutil.rmtree(self.root, ignore_errors=True)
            raise

    def finish(self, ok=True):
        next(iter(self.rings.values())).publish(6, 1 if ok else 2)

    def offline_wait(self):
        self.proc.wait(timeout=60)
        if self.proc.returncode:
            shutil.rmtree(self.root, ignore_errors=True)
            raise RuntimeError("writer stopped")


def worker(dest, root, parent, slow):
    manifest = (dest / "session.json").read_bytes()
    rings = attach(root, json.loads(manifest)["streams"])
    ctl = next(iter(rings.values()))
    total = {k: 0 for k in rings}
    stats = {k: dict(blocks=0, last_id=0, max_commit_ms=0, bytes=0) for k in rings}
    require_native = "model" in json.loads(manifest)["meta"]
    exit_seen = cleanup_seen = False
    start_cpu = time.process_time()
    reason = None
    start = time.monotonic()
    try:
        ctl.publish(7, 1)
        if slow:
            time.sleep(slow)
        last = dict.fromkeys(rings, start)
        while True:
            stop = ctl.read(6)
            if not stop and os.getppid() != parent:
                stop = ctl.read(6) or 2
            more = False
            for k, r in rings.items():
                i = total[k]
                n = r.read(1) - i
                if n <= 0:
                    continue
                now = time.monotonic()
                if (
                    not stop
                    and n < min(len(r.rows) // 4, max(1, 1048576 // DT[k].itemsize))
                    and now - last[k] < 0.25
                ):
                    continue
                more = True
                offset = i % len(r.rows)
                a = r.rows[offset : offset + n].copy()
                total[k] += len(a)
                r.publish(2, total[k])
                s = stats[k]
                key = f"{k}-{s['blocks']:07d}"
                if k == "native":
                    exit_seen = exit_seen or bool(np.any(a["kind"] == 10))
                if k == "event":
                    cleanup_seen = cleanup_seen or bool(np.any(a["kind"] == b"cleanup"))
                # Raw CDR traffic can be high entropy. Avoid saturating one CPU
                # on zlib's match search. Level 0 still has the zlib framing.
                data = zlib.compress(
                    memoryview(a).cast("B"),
                    0
                    if k == "camera_cdr"
                    and len(zlib.compress(memoryview(a).cast("B")[:4096], 1)) > 3500
                    else 1,
                )
                meta = dict(
                    stream=k,
                    block=s["blocks"],
                    count=len(a),
                    first=int(a["id"][0]),
                    last=int(a["id"][-1]),
                    lo=int(a["ns"].min()),
                    hi=int(a["ns"].max()),
                    sha256=sha(data),
                    committed=True,
                )
                commit(dest / (key + ".z"), data)
                dump(dest / (key + ".json"), meta)
                s["blocks"] += 1
                s["last_id"] = meta["last"]
                s["bytes"] += len(data)
                s["max_commit_ms"] = max(
                    s["max_commit_ms"], (time.monotonic() - now) * 1e3
                )
                last[k] = now
            if stop and not more:
                if stop != 1:
                    reason = "producer abort or missing cleanup"
                break
            if not more:
                time.sleep(0.002)
    except Exception as e:
        reason = repr(e)
    finally:
        if require_native and not (
            exit_seen
            and cleanup_seen
            and all(
                total[k]
                for k in (
                    "receiver",
                    "robot",
                    "camera",
                    "odom",
                    "select",
                    "model",
                    "event",
                    "decision",
                )
            )
        ):
            reason = reason or "missing native exit, cleanup or required stream"
        for k, r in rings.items():
            stats[k].update(zip(fields, map(int, r.count[:6])))
            if stats[k]["produced"] != stats[k]["drained"]:
                reason = reason or "queue full, rejected record or producer interrupted"
        try:
            dump(
                dest / "end.json",
                dict(
                    complete=not reason,
                    reason=reason,
                    stats=stats,
                    session_sha256=sha(manifest),
                    writer_cpu_s=time.process_time() - start_cpu,
                    writer_s=time.monotonic() - start,
                ),
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)


class Archive:
    def __init__(self, path):
        self.root = Path(path)
        data = (self.root / "session.json").read_bytes()
        self.session = json.loads(data)
        if self.session["schema"] != 1:
            raise ValueError("unsupported schema")
        self.end = {}
        self.issues = []
        try:
            self.end = json.loads((self.root / "end.json").read_bytes())
            if self.end["session_sha256"] != sha(data) or not self.end["complete"]:
                self.issues.append(self.end.get("reason") or "manifest changed")
        except (OSError, ValueError, KeyError):
            self.issues.append("missing/corrupt end, unknown tail")
        if list(self.root.glob("*.part")):
            self.issues.append("uncommitted files")

    def blocks(self, k):
        """Read only independently committed blocks. Skip and identify damage."""
        for path in sorted(self.root.glob(k + "-*.json")):
            try:
                m = json.loads(path.read_bytes())
                if (
                    not m["committed"]
                    or m["stream"] != k
                    or path.stem != f"{k}-{m['block']:07d}"
                ):
                    raise ValueError("index")
                data = path.with_suffix(".z").read_bytes()
                if sha(data) != m["sha256"]:
                    raise ValueError("checksum")
                a = np.frombuffer(zlib.decompress(data), DT[k])
                if (
                    len(a),
                    int(a["id"][0]),
                    int(a["id"][-1]),
                    int(a["ns"].min()),
                    int(a["ns"].max()),
                ) != (m["count"], m["first"], m["last"], m["lo"], m["hi"]):
                    raise ValueError("metadata")
                yield a
            except Exception as e:
                self.issues.append(f"{path.stem}: {e}")

    def rows(self, k):
        for block in self.blocks(k):
            yield from block

    def check(self):
        counts = {}
        if self.session["meta"].get("model") and set(self.session["streams"]) != set(
            DT
        ):
            self.issues.append("missing stream definitions")
        for k in self.session["streams"]:
            if (
                k not in DT
                or json.loads(json.dumps(DT[k].descr)) != self.session["dtype"][k]
            ):
                raise ValueError("schema mismatch " + k)
            s = self.end.get("stats", {}).get(k, {})
            count = last = chunks = 0
            for a in self.blocks(k):
                ids = a["id"].astype("i8")
                for j in np.flatnonzero(np.diff(ids, prepend=last) != 1):
                    prev = int(ids[j - 1]) if j else last
                    self.issues.append(f"{k}: gap/order {prev + 1}..{int(ids[j]) - 1}")
                count += len(a)
                chunks += 1
                last = int(ids[-1])
            if (
                s.get("produced") != last
                or count != s.get("queued")
                or chunks != s.get("blocks")
                or s.get("last_id") != last
                or s.get("dropped")
                or s.get("rejected")
                or len(list(self.root.glob(k + "-*.z"))) != chunks
            ):
                self.issues.append(
                    f"{k}: saved {count}, tail after {last} through {s.get('produced', 'unknown')}"
                )
            counts[k] = count
        return dict(complete=not self.issues, issues=self.issues, counts=counts)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
