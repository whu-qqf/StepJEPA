"""Trace one reply in a local archive. Never include the resulting raw data in a handoff."""

import argparse
import json
from pathlib import Path
import numpy as np
from .replay import low, need
from .store import Archive
from ..rig_trace import DRIVE


def asdict(r):
    if r is None:
        return None
    return {
        k: r[k].tolist()
        for k in r.dtype.names
        if r.dtype[k].kind != "V" or r.dtype[k].shape
    }


def inspect(a, seq):
    decisions = [d for d in a.rows("decision") if d["seq"] == seq]
    need(len(decisions) == 1, "unknown or duplicate reply")
    events = [asdict(e) for e in a.rows("event") if e["seq"] == seq]
    result = dict(
        decision=asdict(decisions[0]),
        events=events,
        driver=[],
        writes=[],
        protection=[],
    )
    current = None
    last_kind = last_tick = None
    pad = None
    pending = 0
    override = latch_source = None
    for e in a.rows("native"):
        k, s, t = map(int, (e["kind"], e["seq"], e["stamp"]))
        if k == 1:
            tick = int(np.frombuffer(e["data"], "u4", 1, 12)[0])
            if tick != last_tick:
                current, last_tick = e, tick
        if k == 4:
            pending = s
            if s == seq:
                age = t - int(pad["stamp"]) if pad is not None else None
                fresh = age is not None and 0 <= age < 100_000_000
                reason = "live sticks"
                if a.session["meta"].get("zero_only"):
                    reason = "configured zero only"
                elif e["zero"]:
                    reason = latch_source or "latched"
                elif not fresh:
                    reason = "missing or stale pad"
                elif not np.any(decisions[0]["processed"]):
                    reason = "neutral or deadband"
                result["remote"] = dict(
                    reason=reason,
                    fresh=fresh,
                    age_ns=age,
                    pad_id=int(pad["id"]) if pad is not None else None,
                    lx_ly_rx_ry=np.frombuffer(pad["data"], "f", 4)
                    if pad is not None
                    else None,
                    keys=int(np.frombuffer(pad["data"], "u2", 1, 16)[0])
                    if pad is not None
                    else None,
                )
        elif k == 5:
            pending = 0
            override = None
        elif k == 15:
            latch_source = "feedback latch"
            override = dict(reason="feedback latch", source=int(e["id"]))
        elif k == 2:
            pad = e
        elif (
            k == 11 and last_kind == 2 and pad is not None and pad["zero"] != e["zero"]
        ):
            latch_source = "operator latch" if e["zero"] else None
            override = dict(reason="pad latch change", source=int(pad["id"]))
        if s == seq and k not in (1, 6, 7, 8):
            result["driver"].append(asdict(e))
        if k in (9, 15) and (s == seq or (pending and s - 1 == seq)):
            result["protection"].append(
                dict(
                    kind=k,
                    stamp=t,
                    pending=pending or None,
                    info=bytes(e["data"])[: e["size"]] if k == 9 else "latch",
                    last_state=low(current) if current is not None else None,
                )
            )
        if k in (7, 8):
            row = np.frombuffer(e["data"], DRIVE, 1)[0]
            if row["reply_seq"] == seq:
                result["writes"].append(
                    dict(
                        id=int(e["id"]),
                        feedback_id=int(current["id"]),
                        success=k == 7,
                        cycle=t,
                        override=override,
                        drive=asdict(row),
                        envelope=row["requested"] != row["before_rate"],
                        rate_range=abs(row["before_rate"] - row["before_effort"])
                        > 1e-6,
                        effort=row["before_effort"] != row["target"],
                    )
                )
        last_kind = k
    for r in a.rows("model"):
        if r["seq"] == seq:
            mid = int(r["id"])
            age = int(r["age"])
            ids = [mid - min(age, o) for o in (35, 30, 25, 20, 15, 10, 5, 0)]
            result.update(
                model_id=mid,
                state_history_ids=ids,
                depth_history_ids=ids,
                fpm_source=mid - int(age > 0),
                previous_action=mid - 1 if age else None,
                action=r["action"],
                actor=r["actor"],
                state=r["state"],
            )
            break
    for r in a.rows("select"):
        if r["seq"] == seq:
            result["selection"] = asdict(r)
            for stream, key, value in (
                ("camera", "shot", r["shot"]),
                ("odom", "host", r["odom"]),
                ("torso", "recv", r["torso"]),
                ("robot", "seq", r["current"]),
                ("robot", "seq", r["pose"]),
            ):
                if value == -1:
                    continue
                source = next(x for x in a.rows(stream) if x[key] == value)
                result[
                    stream
                    if stream != "robot"
                    else ("current_robot" if value == r["current"] else "pose_robot")
                ] = asdict(source)
            break
    return result


def json_value(x):
    if isinstance(x, bytes):
        return x.decode(errors="replace")
    return x.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("seq", type=int)
    args = parser.parse_args()
    a = Archive(args.archive)
    need(a.check()["complete"], "requires a complete archive")
    d = inspect(a, args.seq)
    if not d["decision"]["active"]:
        d["decision"]["raw"] = d["decision"]["clipped"] = None
    print(json.dumps(d, default=json_value, allow_nan=False))


if __name__ == "__main__":
    main()
