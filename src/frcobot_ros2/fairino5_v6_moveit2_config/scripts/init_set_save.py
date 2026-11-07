#!/usr/bin/env python3
"""Save the current joints rounded to a fixed init_set pose (j1: 90 deg, j2..j6: 10 deg); no motion."""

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
from init_set import (JOINTS, approach_corridor, corridor_from_preview_params,
                      init_set_document)
from joint_corridor import require_positions

PACKAGE = Path("src/frcobot_ros2/fairino5_v6_moveit2_config")


def check_corridor(radians, preview_params):
    """Reject a pose outside the preview/execute joint corridor, which approaches must respect."""
    if not preview_params.is_file():
        return f"corridor not checked ({preview_params} not found)"
    corridor = approach_corridor(corridor_from_preview_params(preview_params))
    if corridor is None:
        return "corridor not applied to approaches"
    require_positions(corridor, JOINTS, [radians[j] for j in JOINTS], "init_set")
    return "inside the approach joint corridor"


class InitSetSave(Node):
    """Same fresh-sample rule as initial_pose_save: newer than the request and <= 0.5 s old."""

    def __init__(self):
        super().__init__("init_set_save")
        self.requested_at = self.get_clock().now().nanoseconds
        self.sample = None
        self.create_subscription(JointState, "/joint_states", self.on_state, qos_profile_sensor_data)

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

    def capture(self, timeout):
        self.get_logger().info("Keep the robot stopped. Waiting for fresh j1..j6 feedback...")
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.sample is None:
                continue
            positions, stamp, stamp_ns = self.sample
            if 0.0 <= (self.get_clock().now().nanoseconds - stamp_ns) / 1e9 <= 0.5:
                return positions, stamp
        raise TimeoutError("No fresh six-joint feedback; init_set was not saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=str(Path.cwd() / PACKAGE / "config/init_set.yaml"))
    parser.add_argument("--preview-params", default=str(Path.cwd() / PACKAGE / "config/path_preview.yaml"))
    parser.add_argument("--history-dir", default=str(Path.cwd() / "captures/history"))
    parser.add_argument("--dry-run", action="store_true", help="print the rounded pose without saving")
    parser.add_argument("--timeout", type=float, default=10.0)
    args, ros_args = parser.parse_known_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(args=ros_args)
    node = InitSetSave()
    result = 0
    try:
        measured, stamp = node.capture(args.timeout)
        now = datetime.now(timezone.utc)
        data = init_set_document(measured, stamp, now)
        for joint in JOINTS:
            node.get_logger().info(
                f"{joint}: {data['measured_positions_deg'][joint]:+9.3f} deg -> "
                f"{data['joint_positions_deg'][joint]:+5d} deg")
        node.get_logger().info(check_corridor(
            data["joint_positions_rad"], Path(args.preview_params).expanduser().absolute()))
        if args.dry_run:
            node.get_logger().info("Dry run: init_set was not saved")
        else:
            path = Path(args.file).expanduser().absolute()
            content = yaml.safe_dump(data, sort_keys=False)
            history = Path(args.history_dir).expanduser().absolute() / (
                f"init_set_{now.strftime('%Y%m%dT%H%M%S_%fZ')}.yaml")
            atomic_write(history, content)
            atomic_write(path, content)
            node.get_logger().info(f"Saved init_set: {path} (history: {history})")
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
