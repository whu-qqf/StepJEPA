"""Construct the torso-yaw frame and exact terrain section under the right ankle."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

os.chdir(Path(__file__).resolve().parent)
raw = np.load("raw.npz")
terrain = np.load("../challenge/floor.npz")
V = terrain["v0"].astype(float)
F = terrain["i0"].reshape(-1, 3)
cam_offset = [0.0487988662332928, 0.01, 0.4378029937970051]
cam_rot = Rot.from_quat([0.004363309284746571, 0.4067366430758002, 0.0, 0.9135367613482678])


def section(v, y):
    tri = v[F]
    tri = tri[
        (tri[:, :, 1].min(1) <= y)
        & (tri[:, :, 1].max(1) >= y)
        & (tri[:, :, 0].min(1) < 1.61)
        & (tri[:, :, 0].max(1) > -0.9)
        & (np.ptp(tri[:, :, 2], axis=1) < 1.0e-6)
    ]
    pts = []
    for t in tri:
        cut = []
        for a, b in zip(t, np.roll(t, 1, axis=0)):
            if (a[1] < y) != (b[1] < y):
                cut.append(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]))
        if len(cut) == 2:
            pts.append([min(cut), max(cut), t[0, 2]])
    ends = sorted(set(np.round(np.array(pts)[:, :2].ravel(), 7)))
    spans = []
    for a, b in zip(ends, ends[1:]):
        if b - a < 1e-6:
            continue
        zs = [h for l, r, h in pts if l <= (a + b) / 2 <= r]
        if not zs:
            continue
        z = max(zs)
        if spans and abs(spans[-1][2] - z) < 1e-6 and abs(a - spans[-1][1]) < 1e-5:
            spans[-1][1] = b
        else:
            spans.append([a, b, z])
    return np.array(spans)


def geometry(j):
    e, k = raw["e_k"][j]
    p = raw["pose"][j].astype(float)
    rot = Rot.from_quat(np.roll(p[:, 3:], -1, axis=1))
    frame = Rot.from_euler("z", -rot[9].as_euler("ZYX")[0])
    xyz = frame.apply(p[:, :3] - p[9, :3])
    Q = frame * rot
    v = frame.apply(V - p[9, :3])
    row = int(np.round(xyz[19, 1] / 0.05)) + 10
    y = (row - 10) * 0.05
    spans = section(v, y)
    x = np.arange(-6, 17) * 0.05
    H = np.array([max(z for l, r, z in spans if l <= i <= r) for i in x])
    assert np.allclose(H, raw["gt"][j, row], atol=1e-5)
    cam = Q[9].apply(cam_offset)
    fy = 18 / np.tan(np.deg2rad(58.29 / 2))
    rays = (Q[9] * cam_rot).apply([[1, 0, 0], [1, 0, -18 / fy]])
    return dict(
        id=j,
        e=int(e),
        t=round(0.04 * int(k), 2),
        y=y,
        row=row,
        xyz=xyz.tolist(),
        quat=np.roll(Q.as_quat(), 1, axis=1).tolist(),
        spans=spans.tolist(),
        cam=cam.tolist(),
        slopes=(rays[:, 2] / rays[:, 0]).tolist(),
    )


G = [geometry(j) for j in range(len(raw["e_k"]))]
Path("views.json").write_text(json.dumps(G, indent=1))
for g in G:
    print(
        g["id"],
        g["t"],
        g["row"],
        np.round(g["cam"], 3),
        np.round(g["slopes"], 2),
        np.round(g["spans"], 3).tolist(),
    )
