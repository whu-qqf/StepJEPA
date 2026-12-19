"""Read-only Unitree joystick diagnostics. No subscriptions during --demo."""

import argparse
from dataclasses import dataclass
import math
import threading
import time

TOPIC = "/wirelesscontroller"
DEADBAND = 0.10
MAX_AGE = 0.20
MAX_FORWARD_SPEED = 0.30
MAX_LATERAL_SPEED = 0.20
MAX_LINEAR_SPEED = 0.30
MAX_YAW_RATE = 1.0


def _axis(value):
    if not math.isfinite(value) or abs(value) > 1.0:
        raise ValueError("Expected joystick axes in [-1, 1]")
    if abs(value) <= DEADBAND:
        return 0.0
    return math.copysign((abs(value) - DEADBAND) / (1 - DEADBAND), value)


@dataclass(frozen=True)
class Sticks:
    lx: float
    ly: float
    rx: float

    def command(self):
        # Clamp the planar command vector, including combined forward + lateral
        # input, to the teleoperation speed limit.
        vx = MAX_FORWARD_SPEED * max(0.0, _axis(self.ly))
        vy = MAX_LATERAL_SPEED * _axis(-self.lx)
        speed = math.hypot(vx, vy)
        if speed > MAX_LINEAR_SPEED:
            scale = MAX_LINEAR_SPEED / speed
            vx *= scale
            vy *= scale
        wz = MAX_YAW_RATE * _axis(-self.rx)
        return vx, vy, wz

    def describe(self):
        vx, vy, wz = self.command()
        return (
            f"L ({self.lx:+.2f}, {self.ly:+.2f})   Rx {self.rx:+.2f}    "
            f"vx {vx:+.2f} m/s   vy {vy:+.2f} m/s   wz {wz:+.2f} rad/s"
        )


class Receiver:
    """One immutable sample with monotonic receipt time. No last-command fallback."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest = None

    def receive(self, msg):
        with self.lock:
            self.latest = (time.monotonic(), Sticks(msg.lx, msg.ly, msg.rx))

    def read(self):
        with self.lock:
            if self.latest is None:
                raise ValueError("Waiting for WirelessController")
            stamp, sticks = self.latest
            if time.monotonic() - stamp > MAX_AGE:
                raise ValueError("Stale WirelessController stream")
        sticks.command()  # validate before use
        return sticks

    def subscribe(self, node, topic):
        from unitree_go.msg import WirelessController
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        return node.create_subscription(WirelessController, topic, self.receive, qos)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--demo", action="store_true", help="Show synthetic axes without a robot or ROS")
    cli.add_argument("--topic", default=TOPIC)
    args = cli.parse_args()
    if args.demo:
        for case, axes in [
            ("center", (0, 0, 0)),
            ("forward", (0, 0.55, 0)),
            ("left", (-1, 0, 0)),
            ("turn right", (0, 0, 1)),
            ("back", (0, -1, 0)),
        ]:
            print(f"{case:12s} {Sticks(*axes).describe()}")
        return

    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node("stepjepa_stick_reader")
    reader = Receiver()
    reader.subscribe(node, args.topic)
    print("Read only. Other controllers may still act on these sticks.", flush=True)
    last = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() - last >= 0.1:
                try:
                    print(reader.read().describe(), flush=True)
                except ValueError as exc:
                    print(exc, flush=True)
                last = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
