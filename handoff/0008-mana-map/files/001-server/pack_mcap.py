"""One local ROS2 MCAP with embedded ros2msg schemas -> 009 packed file. No ROS graph."""
import argparse
import json
from pathlib import Path
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from fast_lio_archive import pack
from fast_lio_input import prepare

C = '/utlidar/cloud_livox_mid360'
I = '/utlidar/imu_livox_mid360'
FIELDS = [('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1),
          ('intensity', 12, 7, 1), ('ring', 16, 4, 1), ('time', 18, 7, 1)]


def records(path, topic, kind):
    with path.open("rb") as f:
        reader = make_reader(f, validate_crcs=True, decoder_factories=[DecoderFactory()])
        prev = -1
        for schema, channel, message, obj in reader.iter_decoded_messages(
                topics=[topic], log_time_order=False):
            if schema.name != 'sensor_msgs/msg/' + kind or channel.topic != topic:
                raise ValueError("Unexpected sensor schema")
            stamp = obj.header.stamp
            head = stamp.sec * 10**9 + stamp.nanosec
            if not 0 <= stamp.nanosec < 10**9 or head <= prev:
                raise ValueError("Invalid or nonmonotonic header")
            prev = head
            yield head, message.log_time, obj
        if prev < 0:
            raise ValueError("Missing " + topic)


def clouds(path):
    for h, log, c in records(path, C, 'PointCloud2'):
        layout = sorted([(v.name, v.offset, v.datatype, v.count) for v in c.fields],
                        key=lambda x: x[1])
        if layout != FIELDS or c.is_bigendian or c.point_step != 22:
            raise ValueError("Unexpected G1 cloud layout")
        yield h, log, c


def trim_edges(stream, start, stop, dropped):
    # Only for future short recordings stopped during a scan. Never fill gaps.
    tail = False
    for i, (h, log, c) in enumerate(stream):
        if tail:
            raise ValueError("Multiple or interior scans outside IMU interval")
        t = prepare(c.data, c.width, c.height, c.row_step)[2]
        if h + round(float(t[0])*1e6) < start:
            if i != 0:
                raise ValueError("More than one uncovered first scan")
            dropped.append("first")
        elif h + round(float(t[-1])*1e6) > stop:
            dropped.append("last")
            tail = True
        else:
            yield h, log, c


def convert(path, dest, trim=False):
    h, log, gyro, accel = [], [], [], []
    for stamp, recorded, obj in records(path, I, 'Imu'):
        h.append(stamp)
        log.append(recorded)
        w, a = obj.angular_velocity, obj.linear_acceleration
        gyro.append([w.x, w.y, w.z])
        accel.append([a.x, a.y, a.z])
    if not 10 < len(h) <= 50000:
        raise ValueError("Unexpected IMU count")
    dropped = []
    stream = clouds(path)
    if trim:
        stream = trim_edges(stream, h[0], h[-1], dropped)
    out = pack(dest, stream, h, log, gyro, accel)
    stats = out["stats"]
    stats["discarded_edges"] = dropped
    if stats["frames"] < 5 or stats["frames"] - stats["covered"] > 1:
        raise ValueError("Check IMU coverage")
    with dest.with_name(dest.name + ".timing.json").open("x") as f:
        json.dump(dict(origin_header_ns=out['origin'], stats=stats), f, indent=2, allow_nan=False)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mcap', type=Path)
    parser.add_argument('packed', type=Path)
    parser.add_argument("--trim-edges", action="store_true", help="Omit at most one uncovered scan per end")
    args = parser.parse_args()
    print(json.dumps(convert(args.mcap, args.packed, args.trim_edges), indent=2))
