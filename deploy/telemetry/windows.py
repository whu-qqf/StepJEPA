"""021 time windows relative to the first forward answer. No reassignment."""

import numpy as np
from ..g1 import SDK_NAMES

EDGES = (
    -0.2,
    0,
    0.06,
    0.12,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1,
    1.25,
    1.5,
    1.75,
    2,
    2.25,
    2.5,
    2.6,
    2.7,
    2.84,
    2.94,
    3.04,
    3.14,
    3.24,
    3.302,
    3.342,
)


def summarize(start, ans, active, models, w, report, sensitivity, xml):
    zero = ans[start]
    tw = (w["sent_ns"] - zero) / 1e9
    result = dict(start=start, windows=[])
    if xml and len(w):
        from .geometry import model, geometry

        geo = geometry(model(xml), SDK_NAMES, w["position"])
        base = (tw >= -1) & (tw < 0)
        if base.any():
            dx = geo["center_feet_mm"]
            dx -= np.median(dx[base])
            dz = geo["height_gap_mm"]
            mask = (tw >= 0) & (abs(dx) > 20)
            i = (
                np.flatnonzero(np.convolve(mask, np.ones(10), "valid") == 10)
                if len(mask) >= 10
                else []
            )
            result["foot_s"] = float(tw[i[0]]) if len(i) else None
        else:
            xml = None

    def med(x):
        return np.median(x, axis=0).tolist()

    spans = list(zip(EDGES, EDGES[1:])) + [(0.499304, 0.842535), (0, 2.5), (2.5, 3.342)]
    if report["triggers"]:
        latch = (report["triggers"][0]["stamp"] - zero) / 1e9
        if latch > 3.342:
            spans.append((3.342, latch))
        spans.append(
            (
                latch,
                max(tw[-1] if len(tw) else latch, (max(ans.values()) - zero) / 1e9)
                + 1e-6,
            )
        )
    for left, h in spans:
        ids = [s for s in active if left <= (ans[s] - zero) / 1e9 < h]
        rows = (tw >= left) & (tw < h)
        v = w[rows]
        out = dict(s=[left, h], replies=len(ids), writes=len(v))
        if ids:
            out.update(
                linear_angular_gravity=med([models[s][1] for s in ids]),
                height_support=med([models[s][2:] for s in ids]),
                action_norm=med([np.linalg.norm(models[s][0]) for s in ids]),
                raw=med([active[s]["raw"][[4, 10, 3, 9]] for s in ids]),
                clip=int(sum(active[s]["mask"].any() for s in ids)),
            )
            if sensitivity:
                out.update(delta_deg_norm=med([sensitivity[s] for s in ids]))
        if len(v):
            for k in ("target", "position", "tau_est"):
                out[k] = med(v[k][:, [4, 10, 3, 9]])
            out["rate"] = int(
                (np.abs(v["before_rate"] - v["before_effort"]) > 1e-6).any(axis=1).sum()
            )
            if xml:
                out.update(
                    dx_mm=float(abs(dx[rows]).max()), dz_mm=float(abs(dz[rows]).max())
                )
        result["windows"].append(out)
    return result
