"""Read the fixed 016 archive, print only relative commands and joint summaries."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

TRACE = "ecfe5d777f2d62d92d2fdeef0550eae36b94b1e051a5c6472fb0ebba93c85ed5"
LEG = "hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll"
ARM = "shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw"
NAMES = [f"{side}_{joint}_joint" for group, sides in
         [(LEG, ["left", "right"]), ("yaw roll pitch", ["waist"]), (ARM, ["left", "right"])]
         for side in sides for joint in group.split()]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def values(x):
    return np.asarray(x, dtype=float).round(7).tolist()


def summary(z):
    d, p = z["drive"], z["policy"]
    check(z["sdk_names"].astype(str).tolist() == NAMES, "joint order")
    check(len(d) == 15000 and len(p) == 2000, "sizes")
    check(all((r["phase"] == 3).all() for r in (d, p)), "phase")
    check(np.all(np.diff(p["seq"].astype(np.int64)) == 1), "policy seq")
    check(np.all(np.diff(d["sent_ns"]) > 0) and np.all(np.diff(p["answer_ns"]) > 0), "time")
    c = p["command"]
    nz = np.flatnonzero(c[:, 0] != 0)
    check(len(nz) == 207 and np.all(np.diff(nz) == 1) and not c[:, 1:].any(), "commands")
    check((c[nz, 0] > 0).all() and c[nz, 0].max() <= .30, "command range")
    check(int(p["seq"][nz[-1]+1]) == 7060, "first zero")
    t0 = p["answer_ns"][nz[0]]
    tp = (p["answer_ns"] - t0) * 1e-9
    td = (d["sent_ns"] - t0) * 1e-9
    check(td[0] < -1 and (td[d["zero_latched"] == 1][0] > 4), "coverage")
    pre = d[(td >= -1) & (td < 0)]
    before = p[(tp >= -1) & (tp < 0)]
    check(len(pre) >= 450 and len(before) >= 45, "baseline")
    q = np.median(pre["position"], axis=0)
    out = dict(sdk=NAMES, q_rad=values(q), q_span_rad=values(np.ptp(pre["position"], axis=0)),
               target_rad=values(np.median(pre["target"], axis=0)),
               tau_est_Nm=values(np.median(pre["tau_est"], axis=0)),
               last_action_sdk=values(before["action"][-1]),
               action_median_sdk=values(np.median(before["action"], axis=0)),
               vx_cmd_mps=values(c[nz, 0]), reply_ms=values(tp[nz]*1000),
               slots=[0, 6, 1, 7, 3, 9, 4, 10, 5, 11, 13, 14], windows=[])
    cuts = [-.2, 0, .06, .12, .2, .3, .4, .5, .6, .7, .8, .9, 1, 1.25, 1.5, 1.75,
            2, 2.25, 2.5, 2.6, 2.7, 2.84, 2.94, 3.04, 3.14, 3.24, 3.302, 3.342]
    slots = out["slots"]
    for a,b in zip(cuts,cuts[1:]):
        w = d[(td >= a) & (td < b)]
        u = p[(tp >= a) & (tp < b)]
        check(len(w) and len(u), "window coverage")
        def med(x):
            return values(np.median(x[:, slots], axis=0))
        out["windows"].append(dict(s=[a,b], n=[len(w),len(u)],
            raw_rad=med(u["raw"]), target_rad=med(w["target"]),
            q_rad=med(w["position"]), tau_est_Nm=med(w["tau_est"]),
            gyro_rad_s=values(np.median(u["gyro"],axis=0)),
            linear_mps=values(np.median(u["linear"],axis=0))))
    return out


if __name__ == "__main__":
    data = Path(sys.argv[1]).read_bytes()
    check(hashlib.sha256(data).hexdigest() == TRACE, "016 archive SHA256")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        print(json.dumps(summary(archive), allow_nan=False, separators=(",", ":")))
