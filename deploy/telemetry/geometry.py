"""Read only G1 rig trace(s). Forward kinematics relative to pelvis and foot axes."""

import hashlib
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
    need(
        (m.nq, m.nv) == (36, 35) and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE, "G1 model"
    )
    return m


def geometry(m, names, q):
    names = list(names)
    need(
        len(set(names)) == len(names) == 29 and q.shape == (len(q), 29), "Joint layout"
    )
    need(np.isfinite(q).all(), "Nonfinite q")
    idx = np.array([int(m.joint(n).qposadr[0]) for n in names])
    need(sorted(idx.tolist()) == list(range(7, 36)), "Joint mapping")
    side = ["left", "right"]
    feet = [m.body(s + "_ankle_roll_link").id for s in side]
    ankles = [m.body(s + "_ankle_pitch_link").id for s in side]
    d = mj.MjData(m)
    d.qpos[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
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
    pelvis = np.array([1.0, 0.0, 0.0])
    pelvis_plane = unit(pelvis - normal * normal[:, :1])
    center = pos[:, :2] + 0.035 * x - 0.035 * z
    delta = center[:, 0] - center[:, 1]
    ankle = pos[:, 2] - pos[:, 3]
    yaw = np.rad2deg(np.arctan2(dot(x, lateral[:, None]), dot(x, fwd[:, None])))
    yaw_ref = np.rad2deg(
        np.arctan2(dot(fwd, np.cross(normal, pelvis_plane)), dot(fwd, pelvis_plane))
    )
    dx = x[:, 0] - x[:, 1]
    return dict(
        center_pelvis_x_mm=1000 * delta[:, 0],
        center_pelvis_plane_mm=1000 * dot(delta, pelvis_plane),
        center_feet_mm=1000 * dot(delta, fwd),
        center_left_axis_mm=1000 * dot(delta, x[:, 0]),
        center_right_axis_mm=1000 * dot(delta, x[:, 1]),
        ankle_feet_mm=1000 * dot(ankle, fwd),
        heel_feet_mm=1000 * dot(delta - 0.085 * dx, fwd),
        toe_feet_mm=1000 * dot(delta + 0.085 * dx, fwd),
        width_mm=1000 * dot(delta, lateral),
        height_gap_mm=1000 * dot(delta, normal),
        feet_vs_pelvis_yaw_deg=yaw_ref,
        left_minus_right_yaw_deg=yaw[:, 0] - yaw[:, 1],
        normals_angle_deg=np.rad2deg(np.arccos(np.clip(dot(z[:, 0], z[:, 1]), -1, 1))),
    )
