"""Build a provisional, gravity-level point map from the 009 offline input. No ROS."""
import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess
import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rotation(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def level(rows):
    g = np.median(rows[:10, 24:27], axis=0)
    require(9 < np.linalg.norm(g) < 11, "Invalid gravity")
    z = -g / np.linalg.norm(g)
    x = rotation(rows[0, 14:18])[:, 0]
    y = np.cross(z, x)
    require(np.linalg.norm(y) > 0.3, "Initial IMU X too close to vertical")
    y /= np.linalg.norm(y)
    return np.stack((np.cross(y, z), y, z))


def read_poses(path, frames):
    with path.open() as f:
        lines = [s.strip() for s in f if s.startswith(("ROW ", "REPLAY_END "))]
    require(lines and sum(l.startswith("REPLAY_END ") for l in lines) == 1 and lines[-1] == f"REPLAY_END {frames}", "Incomplete reader output")
    a = np.array([[float(v) for v in s.split()[1:]] for s in lines if s.startswith("ROW ")])
    require(a.ndim == 2 and a.shape[1] == 34 and len(a) >= 2 and np.isfinite(a).all(), "Bad state")
    require(3 <= frames-len(a) <= 10 and np.array_equal(a[:, 0], np.arange(frames-len(a), frames)),
            "Unexpected initialization or missing update")
    require((np.diff(a[:, 1]) > 0).all() and (a[:, 4] > 0).all(), "Invalid update")
    for j in (14, 30):
        require(np.allclose(np.linalg.norm(a[:, j:j+4], axis=1), 1, atol=1e-6, rtol=0), "Rotation")
    return a


def merge(keys, values):
    order = np.argsort(keys)
    sorted_keys = keys[order]
    i = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    return sorted_keys[i], np.add.reduceat(values[order], i, axis=0)


def fuse(path, rows, basis, voxel, minimum):
    """One centroid vote per scan/voxel. Collapse every 64 scans, then merge."""
    origin = rows[0, 8:11]
    chunks, block = [], []
    total = 0
    with path.open('rb') as f:
        for j, r in enumerate(rows):
            header = f.read(8)
            require(len(header) == 8, "Missing scan header")
            k, n = struct.unpack("<II", header)
            require(k == r[0] and 0 < n < 100000, "Scan/pose mismatch")
            raw = np.fromfile(f, dtype='<f4', count=3*n)
            require(raw.size == 3*n and np.isfinite(raw).all(), "Bad scan payload")
            total += n
            xyz = (raw.reshape(-1, 3) - origin) @ basis.T
            cell = np.floor(xyz / voxel)
            require(abs(cell).max() < 2**20, "Out-of-range voxel index")
            x, y, z = (cell.astype(np.int64) + 2**20).T
            key = (x << 42) | (y << 21) | z
            keys, a = merge(key, np.column_stack((xyz, np.ones(n))))
            a /= a[:, 3:4].copy()
            block.append((keys, a))
            if len(block) == 64 or j+1 == len(rows):
                chunks.append(merge(*(np.concatenate(x) for x in zip(*block))))
                block.clear()
        require(f.read(1) == b'', "Unmatched scan payload")
    keys, sums = merge(*(np.concatenate(x) for x in zip(*chunks)))
    keep = sums[:, 3] >= minimum
    require(keep.any(), "No supported voxels")
    xyz = sums[keep, :3] / sums[keep, 3:4]
    return xyz, total, len(keys)


def pcd(path, xyz):
    n = len(xyz)
    header = ("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
              f"COUNT 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
    with path.open("xb") as f:
        f.write(header.encode("ascii"))
        xyz.astype("<f4").tofile(f)


def build(reader, packed, dest, voxel=0.05, minimum=2):
    require(0.01 <= voxel <= 0.5 and minimum > 0, "Voxel or observation count")
    dest.mkdir()
    with packed.open("rb", buffering=0) as src, (dest/"rows.txt").open("xb") as log:
        magic, frames, samples = struct.unpack("<III", src.read(12))
        require(magic == 0x31524947 and 5 <= frames <= 2000 and 10 < samples <= 50000, "009 header")
        src.seek(0)
        subprocess.run([str(reader.resolve()), str(dest/"scans.bin")], stdin=src, stdout=log, check=True)
    rows = read_poses(dest/"rows.txt", frames)
    basis = level(rows)
    origin = rows[0, 8:11]
    p = (rows[:, 8:11] - origin) @ basis.T
    R = np.array([basis @ rotation(r[14:18]) for r in rows])
    xyz, points, occupied = fuse(dest/"scans.bin", rows, basis, voxel, minimum)
    pcd(dest/"map.pcd", xyz)
    with (dest/"imu_trajectory.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scan", "packed_end_s", "x_m", "y_m", "z_m"] +
                        [f"R{i}{j}" for i in range(3) for j in range(3)])
        for r, t, rot in zip(rows, p, R):
            writer.writerow([int(r[0]), r[1], *t, *rot.ravel()])
    yaw = np.arctan2(R[-1, 1, 0], R[-1, 0, 0])
    stats = dict(input_scans=frames, imu_samples=samples, updates=len(rows),
                 duration_s=rows[-1, 1]-rows[0, 1], voxel_m=voxel, minimum_scans=minimum,
                 deskewed_points=points, occupied_voxels=occupied, retained_voxels=len(xyz),
                 mean_plane_residual_p95_m=np.percentile(rows[:, 5], 95),
                 max_scan_gap_s=np.diff(rows[:, 1]).max(),
                 end_separation_m=np.linalg.norm(p[-1]), end_yaw_deg=np.degrees(yaw),
                 imu_path_m=np.linalg.norm(np.diff(p, axis=0), axis=1).sum(),
                 loop_correction=False, frame="first updated lidar IMU, gravity up, initial IMU X projected")
    with (dest/"frame.json").open("x") as f:
        json.dump(dict(R_map_from_filter=basis.tolist(), origin_in_filter_m=origin.tolist(),
                       sensor="lidar internal IMU", orientation="R_map_from_imu, row major"), f, indent=2)
    with (dest/"stats.json").open("x") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reader", type=Path)
    ap.add_argument("packed", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--minimum", type=int, default=2)
    args = ap.parse_args()
    print(json.dumps(build(args.reader, args.packed, args.output, args.voxel, args.minimum), indent=2))
