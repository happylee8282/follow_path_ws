#!/usr/bin/env python3
"""Save the current six-joint FR5 configuration once; no motion commands."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
import yaml

from capture_start import atomic_write


JOINTS = [f"j{i}" for i in range(1, 7)]


class InitialPoseSave(Node):
    def __init__(self):
        super().__init__("initial_pose_save")
        self.requested_at = self.get_clock().now().nanoseconds
        self.sample = None
        self.create_subscription(JointState, "/joint_states", self.on_state,
                                 qos_profile_sensor_data)

    def on_state(self, message):
        if len(message.name) != len(message.position) or len(set(message.name)) != len(message.name):
            return
        values = dict(zip(message.name, message.position))
        if not all(j in values and math.isfinite(values[j]) for j in JOINTS):
            return
        stamp = message.header.stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
        if stamp_ns <= self.requested_at or not 0.0 <= age <= 0.5:
            return
        self.sample = ({j: float(values[j]) for j in JOINTS}, stamp, stamp_ns)

    def save(self, path, timeout):
        self.get_logger().info("Keep the robot stopped. Waiting for fresh j1..j6 feedback...")
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.sample is None:
                continue
            positions, stamp, stamp_ns = self.sample
            age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
            if not 0.0 <= age <= 0.5:
                continue
            now = datetime.now(timezone.utc)
            data = {
                "schema_version": 1,
                "kind": "fr5_initial_joint_pose",
                "captured_at_utc": now.isoformat(),
                "source": "/joint_states",
                "planning_group": "fairino5_v6_group",
                "units": "rad",
                "joint_state_stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
                "joint_positions": positions,
            }
            content = yaml.safe_dump(data, sort_keys=False)
            history = path.parent / "history" / f"{path.stem}_{now.strftime('%Y%m%dT%H%M%S_%fZ')}.yaml"
            atomic_write(history, content)
            atomic_write(path, content)
            self.get_logger().info(f"Saved initial pose: {path}")
            self.get_logger().info(f"Joint positions (rad): {positions}")
            self.get_logger().info(f"History: {history}")
            return
        raise TimeoutError("No fresh six-joint feedback; initial pose was not saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=str(Path.cwd() / "captures" / "initial_pose.yaml"))
    parser.add_argument("--timeout", type=float, default=10.0)
    args, ros_args = parser.parse_known_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if not args.file.strip():
        parser.error("--file must be nonempty")
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(args=ros_args)
    node = InitialPoseSave()
    result = 0
    try:
        node.save(Path(args.file).expanduser().absolute(), args.timeout)
    except KeyboardInterrupt:
        result = 130
    except Exception as error:
        node.get_logger().error(str(error))
        result = 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
