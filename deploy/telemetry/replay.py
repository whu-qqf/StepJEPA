"""Read-only verification. All joins use recorded source ids, never nearest time."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace as Obj
import numpy as np
import torch

from .capture import D, encode, verify_bundle
from .store import Archive, ENV, budget
from .. import g1
from ..control import to_sdk
from ..joystick import Sticks
from ..rig_trace import DRIVE
from ..vision import read_depth, rectify_grid


def need(ok, text):
    if not ok:
        raise ValueError(text)


class Differences:
    def __init__(self):
        self.stats = {}
        self.first = None

    def check(self, seq, key, actual, stored, tol=0.0):
        a, b = map(np.asarray, (actual, stored))
        need(a.shape == b.shape, f"{seq}: shape {key} {a.shape} vs {b.shape}")
        err = float(np.max(np.abs(a.astype(float) - b.astype(float))))
        need(np.isfinite(err), f"{seq}: nonfinite {key}")
        d = self.stats.setdefault(
            key, dict(atol=tol, count=0, max_abs=0.0, bad=0, first=None)
        )
        d["count"] += 1
        d["max_abs"] = max(err, d["max_abs"])
        if err > tol:
            d["bad"] += 1
            if d["first"] is None:
                d["first"] = seq
            if self.first is None:
                self.first = dict(seq=seq, field=key, error=err)


def index(rows, key):
    items = {}
    for r in rows:
        v = r[key].item()
        need(v not in items, f"duplicate source {key} {v}")
        items[v] = r
    return items


def low(e):
    # HG ABI asserted in state.hpp. Preserve raw incl. CRC, statuses and temperature.
    data = e["data"]
    motors = np.ndarray(
        29,
        dtype=dict(
            names=["q", "dq", "tau", "temp", "status"],
            formats=["f", "f", "f", "2i2", "u4"],
            offsets=[4, 8, 16, 20, 36],
            itemsize=56,
        ),
        buffer=data,
        offset=72,
    )
    imu = np.frombuffer(data, "f", 10, 16)
    return dict(
        tick=int(np.frombuffer(data, "u4", 1, 12)[0]),
        quat=imu[:4],
        gyro=imu[4:7],
        accel=imu[7:10],
        **{k: motors[k] for k in motors.dtype.names},
    )


def verify_drive(a, drive, meta):
    events = {}
    replies = {}
    answer_ns = {}
    for ev in a.rows("event"):
        k = bytes(ev["kind"])
        seq = int(ev["seq"])
        if k == b"answer":
            replies[seq] = bytes(ev["detail"])
            answer_ns[seq] = int(ev["ns"])
        if k == b"request":
            events[seq] = bytes(ev["detail"])
    writes = []
    faults = []
    changed = []
    triggers = []
    first = {}
    zero = False
    expected = None
    received = set()
    requested = set()
    last_low = last_tick = None
    duplicates = 0
    env = os.environ.copy()
    env.pop(ENV, None)
    with subprocess.Popen([drive, "replay"], stdin=subprocess.PIPE, env=env) as p:
        p.stdin.write(meta["wire"].encode() + b"\n")
        for block in a.blocks("native"):
            p.stdin.write(block.tobytes())
            for r in block:
                k, s, t = int(r["kind"]), int(r["seq"]), int(r["stamp"])
                if k == 1:
                    tick = int(np.frombuffer(r["data"], "u4", 1, 12)[0])
                    if tick != last_tick:
                        last_low, last_tick = t, tick
                    else:
                        duplicates += 1
                if k == 4:
                    expected = s
                    requested.add(s)
                    if s in events:
                        need(
                            events[s] == bytes(r["data"])[: r["size"]],
                            f"{s} request wire",
                        )
                if k == 5:
                    need(
                        s == expected
                        and replies.get(s) == bytes(r["data"])[: r["size"]],
                        f"{s} response wire",
                    )
                    received.add(s)
                    expected = None
                if k == 15:
                    state = low(r)
                    limits = [meta["config"]["joints"][j] for j in g1.SDK_NAMES]
                    violations = []
                    for j, limit in enumerate(limits):
                        for field, lo, hi in [
                            ("q", limit["lo"] - 0.01, limit["hi"] + 0.01),
                            ("dq", -limit["speed"], limit["speed"]),
                            ("tau", -limit["effort"], limit["effort"]),
                        ]:
                            v = float(state[field][j])
                            if not lo <= v <= hi:
                                violations.append([j, field, v, lo, hi])
                    triggers.append(
                        dict(
                            seq=s,
                            pending=expected,
                            stamp=t,
                            tick=state["tick"],
                            violations=violations,
                        )
                    )
                if k in (7, 8):
                    w = np.frombuffer(r["data"], DRIVE, 1)[0].copy()
                    need(
                        w["feedback_ns"] == last_low
                        and w["feedback_tick"] == last_tick,
                        f"{s} feedback id",
                    )
                    if k == 7:
                        writes.append(w)
                        first.setdefault(int(w["reply_seq"]), int(w["sent_ns"]))
                if k in (9, 10):
                    faults.append(
                        [
                            k,
                            s,
                            t,
                            bytes(r["data"])[: r["size"]].decode(errors="replace"),
                        ]
                    )
                if bool(r["zero"]) != zero:
                    changed.append((s, t, bool(r["zero"])))
                    zero = not zero
        p.stdin.close()
        need(p.wait(timeout=15) == 0, "native replay mismatch")
    need(events.keys() <= requested, "orphan policy request")
    return (
        np.asarray(writes, dtype=DRIVE),
        dict(
            duplicate_ticks=duplicates,
            faults=faults,
            triggers=triggers,
            latches=changed,
            unconsumed=sorted(replies.keys() - received),
            unanswered=sorted(requested - replies.keys()),
            no_write=sorted(received - first.keys()),
        ),
        events,
        replies,
        answer_ns,
    )


def reconstruct(camera):
    h = Obj(frame_id=bytes(camera["frame"]))
    info = Obj(
        width=int(camera["width"]),
        height=int(camera["height"]),
        header=h,
        p=camera["p"],
    )
    image = Obj(
        width=info.width,
        height=info.height,
        header=h,
        encoding=bytes(camera["encoding"]).decode(),
        is_bigendian=camera["big"],
        step=int(camera["step"]),
        data=bytes(camera["pixels"])[: camera["size"]],
    )
    return read_depth(image, info, rectify_grid(info))


class Hook:
    def reset(self):
        self.last = None

    def model(
        self,
        age,
        start,
        state,
        fpm,
        fpm_input,
        depth,
        intrinsic,
        rotation,
        translation,
        affine,
        states,
        coarse,
        height,
        support,
        feet_body,
        feet_map,
        valid,
        actor,
        action,
    ):
        self.last = dict(
            age=age,
            state=state,
            fpm=fpm,
            fpm_input=fpm_input,
            depth=depth,
            intrinsic=intrinsic,
            rotation=rotation,
            translation=translation,
            affine=affine,
            states=states,
            coarse=coarse,
            height=height,
            support=support,
            feet_body=feet_body,
            feet_map=feet_map,
            valid=valid,
            actor=actor,
            encoded=encode(actor, g1.Q0),
            action=action,
        )


def direct(rt, r, check):
    seq = int(r["seq"])

    def tensor(k):
        return torch.from_numpy(r[k].copy()[None])

    h, p = rt.reconstructor(
        tensor("coarse").to(rt.device), tensor("states").to(rt.device)
    )
    for k, y in [("height", h), ("support", p)]:
        check(seq, "direct." + k, y[0].cpu().numpy().reshape(21, 23), r[k], 1e-4)
    check(
        seq,
        "direct.feet_body",
        rt.foothold(tensor("fpm_input")).numpy().reshape(2, 2),
        r["feet_body"],
        1e-5,
    )
    check(seq, "direct.action", rt.actor(tensor("actor"))[0].numpy(), r["action"], 1e-5)


def ablate(rt, r, mode, previous):
    # Actor-only, all other recorded upstream tensors frozen.
    x = r["actor"].copy()
    if mode == "velocity":
        x[:3] = 0
    elif mode == "posture":
        x[9:38] = g1.Q0
    elif mode == "bev":
        x[101:150] = 0
        x[152:] = 0
    elif mode == "history":
        x[67:96] = 0
    if previous is not None and mode != "history":
        x[67:96] = previous
    return rt.actor(torch.from_numpy(x[None]))[0].numpy()


def source_states(a, meta, check):
    robots = index(a.rows("robot"), "seq")
    receiver = {r["sdk_ns"].item(): r for r in robots.values()}
    need(len(receiver) == len(robots), "ambiguous SDK stamp")
    for e in a.rows("receiver"):
        r = receiver.pop(int(e["stamp"]), None)
        if r is None:
            continue
        src = low(e)
        for k in ("tick", "q", "dq", "tau", "quat", "gyro", "accel"):
            # The fixture only forwards request-time ticks (never the trigger).
            check(int(r["seq"]), "sdk." + k, src[k], r[k])
    need(not receiver, "unresolved receiver ids")
    odom = index(a.rows("odom"), "host")
    bridge = index(a.rows("bridge"), "host")
    need(odom.keys() == bridge.keys(), "unpaired odometry")
    torso = index(a.rows("torso"), "recv")
    cameras = iter(a.rows("camera"))
    current = None
    m_fixture = meta["fixture"]
    raw_camera = iter(a.rows("camera_cdr"))
    raw = None
    imu_ids = set(row["recv"].item() for row in a.rows("torso_raw"))
    for recv in torso:
        need(recv in imu_ids, "torso sample without callback")
    last_camera = 0
    for s in a.rows("select"):
        seq = int(s["seq"])
        # Camera selections are monotone, including exact re-use.
        while current is None or current["shot"] < s["shot"]:
            current = next(cameras, None)
            need(current is not None, f"{seq} missing camera")
        need(current["shot"] == s["shot"], f"{seq} camera id")
        depth = reconstruct(current)
        check(seq, "camera.metres", depth, current["metres"])
        if meta["fixture"]:
            need(
                np.all(
                    np.frombuffer(current["pixels"], "u2")[-480:]
                    == 1050 + int(s["pose"]) % 500
                ),
                "mutable frame overwritten",
            )
        if current["id"] != last_camera:
            # Match the original monotonic callback key, including skipped frames.
            token = round(float(current["shot"]) * 1e9)
            for raw in raw_camera:
                if not raw["info"] and int(raw["ns"]) == token:
                    break
            else:
                raise ValueError(f"{seq}: missing depth callback")
            if m_fixture:
                need(
                    bytes(raw["data"])[: raw["size"]]
                    == bytes(current["pixels"])[: current["size"]],
                    f"{seq} raw pixels",
                )
            last_camera = int(current["id"])
        o = odom[s["odom"]]
        check(seq, "bridge.linear", bridge[s["odom"]]["linear"], o["linear"])
        check(seq, "read.linear", s["linear"], o["linear"])
        imu = torso[s["torso"]] if s["torso"] != -1 else None

        def state(key, quat):
            v = robots[s[key]]
            check(seq, "read." + key, v["quat"], s[quat])
            return g1.State(
                g1.rotation(v["quat"]),
                v["gyro"],
                o["linear"],
                v["q"][g1.WYS_FROM_SDK],
                v["dq"][g1.WYS_FROM_SDK],
                g1.rotation(imu["quat"]) if imu is not None else None,
                imu["gyro"] if imu is not None else None,
            )

        yield (
            int(s["id"]),
            seq,
            depth,
            state("current", "quat"),
            state("pose", "pose_quat"),
        )


@torch.inference_mode()
def replay(args, a):
    torch.set_num_threads(1)
    m = a.session["meta"]
    verify_bundle(args.bundle)
    need(
        m["model"] == D
        and m["sdk"] == list(g1.SDK_NAMES)
        and m["wys_from_sdk"] == g1.WYS_FROM_SDK.tolist()
        and m["q0_wys"] == g1.Q0.tolist()
        and m["scale"] == 0.25,
        "wrong D contract",
    )
    diff = Differences()
    check = diff.check
    w, report, requests, replies, ans = verify_drive(a, args.drive, m)
    decisions = index(a.rows("decision"), "seq")
    need(decisions.keys() == replies.keys(), "decision/reply pairing")
    active = {}
    limits = np.asarray(
        [[m["config"]["joints"][j][k] for k in ("lo", "hi")] for j in g1.SDK_NAMES], "f"
    )
    for seq, d in decisions.items():
        req = requests[seq].split()
        cmd = Sticks(*map(float, req[3:])).command()
        check(seq, "axes", list(map(float, req[3:])), d["axes"])
        check(seq, "processed", cmd, d["processed"])
        check(seq, "command", np.zeros(3) if m.get("zero_only") else cmd, d["command"])
        need(
            int(req[2]) == d["phase"] and (d["phase"] == 3) == d["active"],
            f"{seq} phase",
        )
        if d["active"]:
            active[seq] = d
            check(seq, "wire", np.array(replies[seq].split()[2:], "f"), d["clipped"])
    selected = index(a.rows("select"), "id")
    sources = iter(source_states(a, m, check))
    g1.BUNDLE = args.bundle
    model = g1.Inference(
        args.device,
        m["delay"],
        g1.Head(**{k: m["head"][k] for k in ("xyz", "wxyz")}),
        fast=True,
    )
    model.warmup()
    rt = model.runtime
    rt.trace = hook = Hook()
    epoch = prev = None
    models = {}
    sensitivity = {}
    count = 0
    for r in a.rows("model"):
        seq = int(r["seq"])
        sid = int(r["selected"])
        if r["epoch"] != epoch:
            epoch = int(r["epoch"])
            prev = None
            model.reset()
        if sid:
            while True:
                cid, cs, depth, state, pose = next(sources)
                if cid >= sid:
                    break
            need(cid == sid and seq == cs, f"{seq} selection")
            cmd = active[seq]["command"] if seq else np.zeros(3)
            model.propose(depth, state, cmd, pose)
        else:
            need(not seq, "active record has no selection")
            rt.step(
                np.full((18, 32), 0.1, "f"),
                np.zeros(99, "f"),
                np.zeros(70, "f"),
                g1.K_CROP,
                [1, 0, 0, 0],
                np.zeros(3),
                [[1, 0, 0], [0, 1, 0]],
            )
        for name, y in hook.last.items():
            tol = (
                1e-4
                if name in ("height", "support", "actor", "encoded")
                else (1e-5 if name in ("action", "feet_body", "feet_map") else 0.0)
            )
            check(seq, "rebuilt." + name, y, r[name], tol)
        direct(rt, r, check)
        model.commit(r["action"])
        count += 1
        if seq:
            need(seq not in models, f"duplicate active seq {seq}")
            d = active[seq]
            raw = to_sdk(g1.Q0 + 0.25 * r["action"])
            check(seq, "raw", raw, d["raw"])
            check(seq, "clipped", np.clip(raw, *limits.T), d["clipped"])
            check(seq, "position_mask", d["raw"] != d["clipped"], d["mask"])
            models[seq] = (
                r["action"].copy(),
                r["state"][:9].copy(),
                float(r["height"].mean()),
                float(r["support"].mean()),
            )
            if args.replace:
                val = ablate(rt, r, args.replace, prev)
                sensitivity[seq] = np.r_[
                    np.rad2deg(0.25 * to_sdk(val - r["action"])[[4, 10, 3, 9]]),
                    np.linalg.norm(val) - np.linalg.norm(r["action"]),
                ]
                if args.recursive:
                    prev = val
    for _ in sources:
        pass
    need(models.keys() == active.keys() and count, "missing policy model frames")
    selected_seqs = [int(x["seq"]) for x in selected.values() if x["seq"]]
    need(
        selected_seqs[: len(decisions)] == list(decisions),
        "missing/duplicate selection",
    )
    shots = [float(x["shot"]) for x in selected.values()]
    report.update(
        models=count,
        active=len(active),
        writes=len(w),
        reused_camera=len(shots) - len(set(shots)),
        backend=args.device,
        recorded_backend=m["backend"],
        first=diff.first,
        tensors=diff.stats,
        replacement=args.replace,
        recursive=args.recursive,
    )
    starts = [s for s, d in active.items() if np.any(d["command"] != 0)]
    if m["fixture"]:
        need(
            len(starts) == 207 and starts == list(range(6853, 7060)),
            "207 command coverage",
        )
        check(
            6853,
            "curve",
            [active[s]["command"][0] for s in starts],
            m["expected_vx"],
            1e-6,
        )
        ans = {
            int(e["seq"]): int(e["stamp"]) for e in a.rows("native") if e["kind"] == 5
        }
        trigger = report["triggers"][0]
        z = w[w["zero_latched"] > 0]
        need(
            trigger["pending"] == 7059
            and trigger["violations"][0][:2] == [3, "dq"]
            and z[0]["reply_seq"] == 7058
            and z[0]["feedback_tick"] != trigger["tick"]
            and (z[0]["requested"] == g1.Q0[np.argsort(g1.WYS_FROM_SDK)]).all()
            and np.any(z["reply_seq"] == 7059)
            and np.any(z["reply_seq"] == 7060)
            and report["faults"][0][3] == "gyro"
            and report["faults"][0][2] > w["sent_ns"][-1],
            "fixture latch/final fault",
        )
        need(
            len(w) == 70990
            and len(decisions) == 7100
            and len(shots) == 7100
            and report["reused_camera"] == 417,
            "fixture coverage",
        )
    if starts:
        from .windows import summarize

        report.update(
            summarize(starts[0], ans, active, models, w, report, sensitivity, args.xml)
        )
    report["first"] = diff.first
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("plan", "check", "replay"))
    p.add_argument("archive", type=Path, nargs="?")
    p.add_argument("--seconds", type=float, default=150)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--drive", type=Path)
    p.add_argument("--xml", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--replace", choices=("velocity", "posture", "bev", "history"))
    p.add_argument("--recursive", action="store_true")
    args = p.parse_args()
    if args.mode == "plan":
        print(json.dumps(budget(args.seconds)))
        return
    a = Archive(args.archive)
    summary = a.check()
    if summary["complete"] and args.mode == "replay":
        need(
            args.bundle and args.drive,
            "specify trusted local D bundle and offline verifier",
        )
        summary["replay"] = replay(args, a)
        summary["verified"] = summary["replay"]["first"] is None
    print(json.dumps(summary, allow_nan=False))
    if not summary["complete"] or not summary.get("verified", True):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
