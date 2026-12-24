"""Read back the files and independently check point counts and poses."""
import argparse
import json
from pathlib import Path
import numpy as np
from scene_map import require


def check(root, synthetic=False):
    stats = json.loads((root/"stats.json").read_text())
    desc = json.loads((root/"frame.json").read_text())
    with (root/"map.pcd").open('rb') as f:
        header = [f.readline().strip() for _ in range(11)]
        n = stats["retained_voxels"]
        require(header[2] == b"FIELDS x y z" and header[9] == f"POINTS {n}".encode()
                and header[10] == b"DATA binary" and n > 0, "Bad PCD")
        require((root/"map.pcd").stat().st_size == f.tell()+12*n, "PCD length")
        xyz = np.fromfile(f, dtype="<f4").reshape(n, 3)
    require(np.isfinite(xyz).all(), "Nonfinite map")
    a = np.loadtxt(root/"imu_trajectory.csv", delimiter=",", skiprows=1)
    require(a.shape == (stats["updates"], 14) and np.isfinite(a).all(), "Bad trajectory")
    require((np.diff(a[:, 0]) == 1).all() and (np.diff(a[:, 1]) > 0).all()
            and a[-1, 0] == stats["input_scans"]-1, "Index or time gap")
    r = a[:, 5:].reshape(-1, 3, 3)
    for rot in (r, np.array(desc["R_map_from_filter"])):
        require(np.allclose(rot @ rot.swapaxes(-1, -2), np.eye(3), atol=1e-6)
                and np.allclose(np.linalg.det(rot), 1, atol=1e-6), "Rotation")
    np.testing.assert_allclose(a[0, 2:5], 0, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(a[-1, 2:5]), stats["end_separation_m"])
    np.testing.assert_allclose(np.linalg.norm(np.diff(a[:, 2:5], axis=0), axis=1).sum(),
                               stats["imu_path_m"])
    out = dict(updates=len(a), retained_voxels=n)
    if synthetic:
        from fast_lio_archive import motion
        require(len(a) == 57 and stats["input_scans"] == 60, "Expected 009 fixture")
        target = motion(a[:, 1]-1)[0][:, None]*[1., 0., 0.]
        errors = np.linalg.norm(a[:, 2:5]-target, axis=1)
        plane = np.min(abs(abs(xyz)-3.), axis=1)
        out.update(position_p95_m=float(np.percentile(errors, 95)),
                   nearest_plane_p95_m=float(np.percentile(plane, 95)))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Only with 009 planes or corners")
    args = parser.parse_args()
    print(json.dumps(check(args.output, args.synthetic), indent=2))
