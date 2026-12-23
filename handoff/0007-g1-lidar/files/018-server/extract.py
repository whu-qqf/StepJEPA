"""Generate two serial, file-only adapters from pinned, unmodified Git blobs."""

import sys
import subprocess
from pathlib import Path

DLIO = "c8acc37100e349d70a9d8432d656cbce7e5072cd"
POINT = "a8e2d0d5090af97ead8dd4fac3d37cf3dbb33ff7"


def export(path, rev, dest):
    def git(*args):
        return subprocess.check_output(["git", "-C", path, *args])

    for key in (
        git("ls-tree", "-r", "--name-only", rev, "src", "include", "LICENSE")
        .decode()
        .splitlines()
    ):
        dest_file = dest / key
        dest_file.parent.mkdir(exist_ok=True, parents=True)
        dest_file.write_bytes(git("show", rev + ":" + key))


def pick(path, *spans):
    s = path.read_text().splitlines(keepends=True)
    return "".join("".join(s[start - 1 : end]) for start, end in spans)


def point(root):
    src = root / "src"
    inc = root / "include"
    for p in (
        src / "Estimator.h",
        src / "IMU_Processing.hpp",
        src / "parameters.h",
        inc / "common_lib.h",
    ):
        s = "".join(
            line
            for line in p.read_text().splitlines(keepends=True)
            if not line.startswith(
                (
                    "#include <rclcpp",
                    "#include <pcl/io/",
                    "#include <tf2",
                    "#include <pcl_conversions",
                    "#include <sensor_msgs",
                    "#include <nav_msgs",
                    "#include <geometry_msgs",
                    '#include "preprocess',
                    "extern shared_ptr<Preprocess>",
                    "void readParameters",
                    "    rclcpp::Logger",
                    "          logger(rclcpp",
                )
            )
        )
        s = s.replace("gravity_align_(false),", "gravity_align_(false) {")
        if p.name == "common_lib.h":
            s = s.split("inline double get_time_sec")[0] + "\n#endif\n"
        p.write_text(s)
    lm = src / "laserMapping.cpp"
    h = pick(src / "parameters.cpp", (1, 31), (33, 33)) + pick(
        lm, (11, 11), (19, 19), (27, 74), (119, 199), (361, 495)
    )
    init = pick(lm, (721, 761)).replace("p_pre->lidar_type = ", "")
    # G1 overlay selects the output-state filter. No ROS publishing or debug files.
    loop = (
        pick(lm, (827, 923), (925, 1069), (1086, 1097)) + "}\n" + pick(lm, (1255, 1262))
    )
    loop = loop.replace("reserve(feats_down_size)", "resize(feats_down_size)")
    loop = loop.replace("*(imu_deque.front())", "*imu_deque.at(0)")
    loop = loop.replace(
        "if (feats_undistort->empty()",
        "if (!feats_undistort || feats_undistort->empty()",
    )
    loop = loop.replace(
        "if (flg_first_scan) {",
        'if (Measures.imu.empty()) throw std::runtime_error("empty startup IMU");\nif (flg_first_scan) {',
    )
    loop = loop.replace(
        "time_current = point_body.curvature / 1000.0 + pcl_beg_time;",
        """time_current = point_body.curvature / 1000.0 + pcl_beg_time;
                    if (!is_first_frame && time_current < time_predict_last_const) ++negative;""",
    )
    for name, data in [("point.h", h), ("init.inc", init), ("loop.inc", loop)]:
        (root / name).write_text(data)


def dlio(root):
    h = pick(
        root / "include/dlio/odom.h",
        (1, 13),
        (26, 34),
        (41, 49),
        (52, 53),
        (58, 58),
        (68, 109),
        (136, None),
    )
    h = h.replace(": public rclcpp::Node", "").replace("rclcpp::Time", "double")
    cc = root / "src/dlio/odom.cc"
    code = (
        pick(cc, (24, 32), (58, 136))
        + "\n}\n"
        + pick(cc, (178, 178), (535, 756), (859, 1366), (1415, 1460), (1535, 1804))
    )
    code = "".join(
        line
        for line in code.splitlines(keepends=True)
        if not any(
            k in line
            for k in (
                "convex_hull.",
                "concave_hull.",
                "this->computeConvexHull();",
                "this->computeConcaveHull();",
                "this->publish_keyframe_thread",
                "this->length_traversed;",
            )
        )
    )
    code = code.replace(
        "i <= this->original_scan->points.size()",
        "i < this->original_scan->points.size()",
    )
    code = code.replace("this->transformImu( imu_raw )", "imu_raw")
    code = code.replace(
        "rclcpp::Time(this->scan_header_stamp).seconds()", "this->scan_header_stamp"
    )
    code = code.replace(
        "rclcpp::Time(imu->header.stamp).seconds()", "imu->header.stamp"
    )
    code = code.replace(
        "this->submap_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready",
        "true",
    )
    code = code.replace(
        "this->cv_imu_stamp.wait(lock, [this, &end_time]{ return this->imu_buffer.front().stamp >= end_time; });",
        'throw std::runtime_error("scan outruns IMU");',
    )
    h = "".join(
        line for line in h.splitlines(keepends=True) if "Hull<PointType>" not in line
    )
    (root / "dlio.h").write_text(h)
    (root / "dlio.inc").write_text(code)


if __name__ == "__main__":
    for path, rev, dirname, edit in [
        (sys.argv[1], DLIO, "d", dlio),
        (sys.argv[2], POINT, "p", point),
    ]:
        dest = Path(dirname)
        dest.mkdir()
        export(path, rev, dest)
        edit(dest)
