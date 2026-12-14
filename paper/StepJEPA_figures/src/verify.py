import json
from pathlib import Path

import numpy as np
import trimesh

d = json.load(open("shots.json"))
for n in d:
    c = d[n]
    e = c["env"]
    k = c["ref"]
    p = Path(c["folder"])
    state = np.load(p / "frames.npz")
    terrain = np.load(p / "floor.npz")
    grid = np.load(n + "_grid.npz")
    xyz = grid["xyz_m"].reshape(-1, 3) + grid["origin_w"]
    done = state["done"][:, c.get("packed", e)]
    last = int(np.where(done.any(1))[0][0])
    assert done[last, 0] and not done[last, 1:3].any() and max(c["steps"]) * 2 <= last
    assert np.array_equal(grid["height_m"], state["pred"][k, c.get("packed", e), 0])
    assert (
        np.max(
            abs(
                xyz[:, 2]
                - state["pose"][k, c.get("packed", e), 9, 2]
                - state["pred"][k, c.get("packed", e), 0].ravel()
            )
        )
        < 1e-6
    )
    gt = state["gt"][k, c.get("packed", e)].ravel() + state["pose"][k, c.get("packed", e), 9, 2]
    V = terrain["v0"]
    F = terrain["i0"].reshape(-1, 3)
    t = V[F]
    mask = (
        (t[:, :, :2].max(1) >= xyz[:, :2].min(0) - 0.45)
        & (t[:, :, :2].min(1) <= xyz[:, :2].max(0) + 0.45)
    ).all(1)
    mesh = trimesh.Trimesh(V, F[mask], process=False)
    loc = xyz.copy()
    loc[:, 2] += 6
    points, idx, _ = mesh.ray.intersects_location(
        loc, np.tile([0, 0, -1], (len(gt), 1)), multiple_hits=False
    )
    dif = np.abs(gt[idx] - points[:, 2])
    assert len(idx) == len(gt) and dif.max() < 0.001
    print(
        n,
        "matches",
        sum(dif < 0.001),
        "of",
        len(gt),
        "max",
        dif.max(),
        "median",
        np.median(dif),
        "arrived at",
        (last + 1) * 0.02,
        "s",
    )

    if "tread_plane_z" in c:
        keep = grid["display_candidates"].ravel()
        assert np.array_equal(np.sort(idx), np.arange(keep.size))
        assert np.array_equal(keep[idx], abs(points[:, 2] - c["tread_plane_z"]) < 0.001)
        assert np.array_equal(keep, abs(gt - c["tread_plane_z"]) < 0.001)
        print(
            n,
            "tread cells",
            keep.sum(),
            "of",
            keep.size,
            "MAE cm",
            100 * np.mean(abs(xyz[keep, 2] - gt[keep])),
        )
    if n == "narrow_stones":
        # Distance to a physical tread edge in XY, independent of the predicted maps.
        from shapely.geometry import Point, Polygon
        from shapely.ops import unary_union

        faces = t[mask]
        tops = faces[np.all(abs(faces[:, :, 2] - c["tread_plane_z"]) < 1.0e-5, axis=1)]
        outline = unary_union([Polygon(f[:, :2]) for f in tops]).boundary
        edge = np.array([outline.distance(Point(pt[:2])) for pt in xyz[keep]])
        err = xyz[keep, 2] - gt[keep]
        for name, sel in [("outer 5cm", edge <= 0.05), ("interior", edge > 0.05)]:
            print(
                name,
                sel.sum(),
                "MAE cm",
                100 * abs(err[sel]).mean(),
                "median signed error cm",
                100 * np.median(err[sel]),
            )
        np.savetxt(
            "tread_heights.csv",
            np.column_stack([np.argwhere(keep.reshape(21, 23)), xyz[keep], gt[keep], err, edge]),
            delimiter=",",
            fmt=["%d", "%d"] + ["%.7f"] * 6,
            header="row,col,world_x_m,world_y_m,predicted_z_m,terrain_z_m,error_m,distance_to_edge_m",
            comments="",
        )
