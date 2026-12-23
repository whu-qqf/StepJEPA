"""Synthetic virtual clock. No robot, transport or sensor constructors."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import torch

from .. import g1
from ..control import to_sdk
from ..rig import profile, Responder
from ..vision import read_depth, rectify_grid
from types import SimpleNamespace as Obj
from .capture import Capture, metadata
from .store import Session, ENV, sha


def stats(values, period):
    return dict(
        ns=np.percentile(values, [50, 95, 99, 100]).tolist(),
        over=int(np.sum(np.array(values) > period)),
    )


def run(args, session, wire, limits, commands):
    env = os.environ.copy()
    env.pop(ENV, None)
    if session:
        rings = session.rings
        cap = Capture(rings)
        env[ENV] = str(session.root)
    g1.BUNDLE = args.bundle
    model = g1.Inference(args.device, 0, fast=True)
    if session:
        model.audit = model.runtime.trace = cap
        cap.event("init")
        model.reset()
    model.warmup()
    if session:
        cap.event("warm", str(model.runtime._graph is not None))
    responder = Responder(model, limits)
    info = Obj(
        width=480,
        height=270,
        header=Obj(frame_id="depth"),
        p=(242.0, 0, 240, 0, 0, 242.0, 135, 0, 0, 0, 1, 0),
    )
    maps = rectify_grid(info)
    pixels = np.full((270, 480), 1150, dtype="<u2")
    pixels[:9] = 0
    image = Obj(
        width=480,
        height=270,
        header=info.header,
        encoding="16UC1",
        step=960,
        is_bigendian=False,
    )
    quat = np.array([1, 0, 0, 0], np.float32)
    z = np.zeros(3, np.float32)
    q = g1.Q0.copy()
    sdk = to_sdk(q)
    dq = np.zeros_like(q)
    digest = hashlib.sha256()
    elapsed = []
    start = time.monotonic()
    cpu = time.process_time()
    with subprocess.Popen(
        [args.drive, "fixture"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as p:
        p.stdin.write(
            wire + b"\n" + (" ".join(map(str, 0.1 + 3 * commands)) + "\n").encode()
        )
        p.stdin.flush()
        for line in p.stdout:
            if line.startswith(b"DONE"):
                result = list(map(int, line.split()[1:]))
                break
            packet, t, tick = line.rstrip().rsplit(b" ", 2)
            seq = int(packet.split()[1])
            if seq < 3405:
                time.sleep(
                    0.004
                )  # fixed virtual-clock acceleration, independent of recorder
            t, tick = int(t), int(tick)
            if session:
                cap.begin(packet)
            # Virtual receiver packet ids equal ticks, including the trigger between ticks.
            if seq % 17 != 0:
                shot = t / 1e9
                pixels[-60:] = 1050 + seq % 500
                image.data = pixels.tobytes()
                depth = read_depth(image, info, maps)
                if session:
                    rings["camera_cdr"].emit(
                        dict(info=False, size=len(image.data), data=image.data), t
                    )
                    rings["camera"].emit(
                        dict(
                            shot=shot,
                            header_ns=t,
                            frame=b"depth",
                            width=480,
                            height=270,
                            encoding=b"16UC1",
                            step=960,
                            big=False,
                            p=info.p,
                            size=len(image.data),
                            pixels=image.data,
                            valid=True,
                            metres=depth,
                        ),
                        t,
                    )
                    pixels[-1] = 4  # re-use host storage immediately
            linear = np.array([0.003 * np.sin(seq * 0.1), 0.0, 0.0], np.float64)
            state = g1.State(g1.rotation(quat), z, linear, q, dq)
            if session:
                # Virtual bridge forwards only request-time LowStates, full 500 Hz native streams retained.
                rings["robot"].emit(
                    dict(
                        seq=seq,
                        recv=t / 1e9,
                        sdk_ns=t,
                        tick=tick,
                        mode=5,
                        q=sdk,
                        dq=dq,
                        tau=dq,
                        quat=quat,
                        gyro=z,
                        accel=z,
                    ),
                    t,
                )
                rings["odom"].emit(
                    dict(
                        host=t / 1e9,
                        header_ns=t,
                        parent=b"world",
                        child=b"robot_center",
                        pose=(0, 0, 0, 0, 0, 0, 1),
                        pose_cov=0,
                        linear=linear,
                        angular=z,
                        twist_cov=0,
                    ),
                    t,
                )
                rings["bridge"].emit(dict(host=t / 1e9, seq=seq, linear=linear), t)
                rings["torso_raw"].emit(
                    dict(recv=t / 1e9, size=40, data=quat.tobytes() + 2 * z.tobytes()),
                    t,
                )
                rings["torso"].emit(dict(recv=t / 1e9, quat=quat, gyro=z, accel=z), t)
                cap.selected = rings["select"].emit(
                    dict(
                        current=seq,
                        pose=seq if seq % 17 else seq - 1,
                        shot=shot,
                        odom=t / 1e9,
                        torso=t / 1e9,
                        linear=linear,
                        quat=quat,
                        pose_quat=quat,
                        seq=seq,
                    ),
                    t,
                )
            before = time.monotonic_ns()
            answer = responder.answer(packet.decode(), (depth, state, state, 0))
            if session:
                cap.event("answer", answer)
            p.stdin.write(answer + b"\n")
            p.stdin.flush()
            if session:
                cap.event("sent")
            if responder.phase == 3:
                elapsed.append(time.monotonic_ns() - before)
            digest.update(packet + answer)
        else:
            raise RuntimeError("native fixture interrupted")
        if p.wait(timeout=10):
            raise RuntimeError("fixture failed")
    if session:
        cap.event("cleanup", "expected synthetic gyro stop")
    return dict(
        replies=seq,
        writes=result[0],
        drive_digest=result[1],
        packets_sha256=digest.hexdigest(),
        drive_cost_ns=result[2:6],
        drive_over=result[6],
        active_reply=stats(elapsed, 20000000),
        wall_s=time.monotonic() - start,
        parent_cpu_s=time.process_time() - cpu,
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    parser = argparse.ArgumentParser()
    for key in ("dest", "entry", "bundle", "drive", "profile"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.profile.read_text())
    # Synthetic unlimited virtual profile, no on-disk config change.
    cfg.update(duration=0.0, unit_id="fixture")
    wire, limits = profile(cfg, "fixture", allow_policy=True)
    data = args.entry.read_bytes()
    if sha(data) != "c5aa48eb9a789aca22df881270ab53d78e97987f1a58e1d10f8597b6bed575a1":
        raise ValueError("expected 021 command source")
    commands = np.array(json.loads(data)["vx_cmd_mps"])
    meta = metadata(
        args.bundle, args.device, cfg, wire, asdict(g1.Head()), [args.drive], True
    )
    meta.update(
        command_source=sha(data), head_source="nominal", expected_vx=commands.tolist()
    )
    off = run(args, None, wire, limits, commands)
    print("OFF", json.dumps(off), flush=True)
    session = Session(args.dest, meta, 145)
    try:
        on = run(args, session, wire, limits, commands)
        print("ON", json.dumps(on), flush=True)
        for key in ("replies", "writes", "drive_digest", "packets_sha256"):
            if on[key] != off[key]:
                raise RuntimeError("instrumentation changed " + key)
    except BaseException:
        session.finish(False)
        raise
    session.finish()
    session.offline_wait()
    if not json.loads((args.dest / "end.json").read_bytes())["complete"]:
        raise RuntimeError("recording incomplete")
    print((args.dest / "end.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
