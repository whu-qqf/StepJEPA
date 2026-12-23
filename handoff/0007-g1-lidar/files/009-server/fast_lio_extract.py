"""Prepare a private offline-only translation unit from verified df4772e files."""

from pathlib import Path
import hashlib
import sys

DIGEST = "25031ba56f194196bff1d352d726d5fd1455f9af0d866b6ba6ebf10396e63e48"


def extract(root, dest):
    paths = [
        *root.glob("include/IKFoM_toolkit/**/*.hpp"),
        *root.glob("include/ikd-Tree/ikd_Tree.*"),
        *(
            root / k
            for k in (
                "include/common_lib.h",
                "include/so3_math.h",
                "include/use-ikfom.hpp",
                "src/IMU_Processing.hpp",
                "src/laserMapping.cpp",
            )
        ),
    ]
    raw = {str(f.relative_to(root)): f.read_bytes() for f in sorted(paths)}
    h = hashlib.sha256()
    for k, v in raw.items():
        h.update(k.encode() + b"\0" + v + b"\0")
    if h.hexdigest() != DIGEST:
        raise ValueError("Expected unmodified df4772e FAST_LIO source subset")
    dest.mkdir()
    for key, data in raw.items():
        if key == "src/laserMapping.cpp":
            lines = data.decode().splitlines(keepends=True)
            # License, globals, transforms, map, synchronization, measurement model.
            ranges = [
                (1, 34),
                (67, 138),
                (145, 145),
                (171, 292),
                (391, 501),
                (691, 812),
            ]
            code = "".join("".join(lines[a - 1 : b]) for a, b in ranges)
            for obj in ["laserCloudOri", "corr_normvect"]:
                code = code.replace(
                    obj + "->clear();", obj + "->resize(feats_down_size);"
                )
            (dest / "mapping.inc").write_text(code)
            continue
        out = dest / key.removeprefix("include/").removeprefix("src/")
        out.parent.mkdir(parents=True, exist_ok=True)
        if key in ("src/IMU_Processing.hpp", "include/common_lib.h"):
            s = data.decode()
            s = "".join(
                line
                for line in s.splitlines(keepends=True)
                if not line.startswith(
                    (
                        "#include <nav_msgs/",
                        "#include <sensor_msgs/",
                        "#include <fast_lio/",
                        "#include <pcl_conversions/",
                        "#include <geometry_msgs/",
                        "#include <pcl/kdtree/",
                    )
                )
            )
            if key.endswith("common_lib.h"):
                s = s.split("double get_time_sec(")[0] + "#endif\n"
            else:
                s = s.replace("rclcpp::Time(", "OfflineStamp(")
                s = s.replace(
                    "double last_lidar_end_time_;", "double last_lidar_end_time_ = 0.0;"
                )
                s = s.replace('fout_imu.open(DEBUG_FILE_DIR("imu.txt"),ios::out);', "")
                s = s.replace(
                    "class ImuProcess\n{\n public:",
                    "class ImuProcess\n{\n public:\n  double scale() const { return G_m_s2 / mean_acc.norm(); }",
                )
            data = s.encode()
        out.write_bytes(data)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
