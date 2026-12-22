"""Read only G1 rig trace(s). Forward kinematics relative to pelvis and foot axes."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco as mj
import numpy as np

XML_PIN = "106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    need(np.all(norm > 1e-6), "Ambiguous reference axes")
    return v / norm


def dot(u, v):
    return (u * v).sum(axis=-1)


def model(xml):
    need(hashlib.sha256(xml.read_bytes()).hexdigest() == XML_PIN, "Wrong XML")
    m = mj.MjModel.from_xml_path(str(xml))
    need((m.nq, m.nv) == (36, 35) and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE, "G1 model")
    return m


def geometry(m, names, q):
    names = list(names)
    need(len(set(names)) == len(names) == 29 and q.shape == (len(q), 29), "Joint layout")
    need(np.isfinite(q).all(), "Nonfinite q")
    idx = np.array([int(m.joint(n).qposadr[0]) for n in names])
    need(sorted(idx.tolist()) == list(range(7, 36)), "Joint mapping")
    side = ["left", "right"]
    feet = [m.body(s + "_ankle_roll_link").id for s in side]
    ankles = [m.body(s + "_ankle_pitch_link").id for s in side]
    d = mj.MjData(m)
    d.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
    pos = np.empty((len(q), 4, 3))
    rot = np.empty((len(q), 2, 3, 3))
    for i, row in enumerate(q):
        d.qpos[idx] = row
        mj.mj_kinematics(m, d)
        pos[i] = d.xpos[feet + ankles]
        rot[i] = d.xmat[feet].reshape(2, 3, 3)
    x, z = rot[..., 0], rot[..., 2]
    normal = unit(z.sum(axis=1))
    lateral = unit(np.cross(normal, x.sum(axis=1)))
    fwd = unit(np.cross(lateral, normal))
    pelvis = np.array([1., 0., 0.])
    pelvis_plane = unit(pelvis - normal * normal[:, :1])
    center = pos[:, :2] + .035*x - .035*z
    delta = center[:, 0] - center[:, 1]
    ankle = pos[:, 2] - pos[:, 3]
    yaw = np.rad2deg(np.arctan2(dot(x, lateral[:, None]), dot(x, fwd[:, None])))
    yaw_ref = np.rad2deg(np.arctan2(dot(fwd, np.cross(normal, pelvis_plane)), dot(fwd, pelvis_plane)))
    dx = x[:, 0] - x[:, 1]
    return dict(center_pelvis_x_mm=1000*delta[:, 0],
                center_pelvis_plane_mm=1000*dot(delta, pelvis_plane),
                center_feet_mm=1000*dot(delta, fwd),
                center_left_axis_mm=1000*dot(delta, x[:, 0]),
                center_right_axis_mm=1000*dot(delta, x[:, 1]),
                ankle_feet_mm=1000*dot(ankle, fwd),
                heel_feet_mm=1000*dot(delta-.085*dx, fwd),
                toe_feet_mm=1000*dot(delta+.085*dx, fwd),
                width_mm=1000*dot(delta, lateral),
                height_gap_mm=1000*dot(delta, normal),
                feet_vs_pelvis_yaw_deg=yaw_ref,
                left_minus_right_yaw_deg=yaw[:, 0]-yaw[:, 1],
                normals_angle_deg=np.rad2deg(np.arccos(np.clip(dot(z[:, 0], z[:, 1]), -1, 1))))


def read(path, phase):
    with np.load(path, allow_pickle=False) as arc:
        names = [s.decode() if isinstance(s, bytes) else str(s) for s in arc["sdk_names"]]
        d = arc["drive"]
        p = arc["policy"]
    rows = np.flatnonzero(d["phase"] == phase)
    need(len(rows) > 1 and (np.diff(rows) == 1).all(), "Expected contiguous phase")
    d = d[rows]
    need((np.diff(d["sent_ns"].astype(np.int64)) > 0).all(), "Time order")
    need(all(np.isfinite(d[k]).all() for k in ("position", "target", "tau_est")), "Nonfinite")
    if phase == 3:
        policy = p[p["phase"] == 3]
        need(len(policy) > 0 and (np.diff(policy["seq"].astype(np.int64)) > 0).all(), "Sequence")
        need(np.all(policy["command"] == 0), "Expected zero commands")
        at = np.searchsorted(policy["seq"], d["reply_seq"])
        need(np.all(at < len(policy)) and np.array_equal(policy["seq"][at], d["reply_seq"]), "Pairing")
        need(np.array_equal(policy["clipped"][at], d["requested"]), "Request mismatch")
    return names, d


def analyze(m, path, phase):
    names, d = read(path, phase)
    t = (d["sent_ns"]-d["sent_ns"][0])*1.e-9
    q = d["position"].astype(float)
    g = geometry(m, names, q)
    a, k, h = [[names.index(s + "_" + j + "_joint") for s in ("left", "right")]
               for j in ("ankle_pitch", "knee", "hip_pitch")]
    e = d["target"][:, a]-q[:, a]
    g.update(ankle_pitch_L_R_deg=np.rad2deg(q[:, a[0]]-q[:, a[1]]),
             knee_L_R_deg=np.rad2deg(q[:, k[0]]-q[:, k[1]]),
             hip_pitch_L_R_deg=np.rad2deg(q[:, h[0]]-q[:, h[1]]),
             ankle_error_R_L_deg=np.rad2deg(e[:, 1]-e[:, 0]),
             ankle_tau_R_L_Nm=d["tau_est"][:, a[1]]-d["tau_est"][:, a[0]])
    def stats(arr):
        return [round(float(x), 4) for x in np.percentile(arr, [5, 50, 95])]
    def window(mask):
        return {name: stats(v[mask])[1] for name, v in g.items()
                if name in ("center_pelvis_x_mm", "center_feet_mm", "width_mm",
                            "ankle_error_R_L_deg", "ankle_tau_R_L_Nm", "feet_vs_pelvis_yaw_deg")}
    stride = 1 if phase == 2 else 5
    n = max(1, int(round(t[-1]/stride)))
    edges = np.arange(n+1)*stride
    edges[-1] = max(edges[-1], t[-1]+.001)
    return dict(phase=phase, writes=len(d), span_s=round(float(t[-1]), 5),
                ankle_rad_mean_L_R=q[:, a].mean(0).round(6).tolist(),
                ankle_target_rad_mean_L_R=d["target"][:, a].astype(float).mean(0).round(6).tolist(),
                p05_p50_p95={name:stats(v) for name, v in g.items()},
                windows=[dict(start_s=int(lo), **window((t >= lo) & (t < hi))) for lo, hi in zip(edges,edges[1:])],
                last_second=window(t>=t[-1]-1.))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--hold", type=Path)
    p.add_argument("--s60", type=Path)
    p.add_argument("--s90", type=Path)
    args = p.parse_args()
    m = model(args.xml)
    out = {}
    for key in ("hold", "s60", "s90"):
        path = getattr(args, key)
        if path is not None:
            out[key] = analyze(m, path, 2 if key == "hold" else 3)
    need(out, "Provide at least one trace")
    print(json.dumps(out, indent=2, allow_nan=False))
