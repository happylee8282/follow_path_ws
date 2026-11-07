#!/usr/bin/env python3
"""Save one fresh base_link -> fr5_tool_tcp pose; never send robot commands."""

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import tempfile
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
import yaml


BASE_FRAME = "base_link"
TCP_FRAME = "fr5_tool_tcp"


def atomic_write(path, text):
    """Keep an existing capture intact if writing the replacement fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class CaptureStart(Node):
    def __init__(self):
        super().__init__("capture_start")
        self.declare_parameter("output_file", str(Path.cwd() / "captures" / "start_pose.yaml"))
        self.declare_parameter("timeout_sec", 10.0)
        self.declare_parameter("max_age_sec", 0.5)
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)

    def capture(self):
        output_name = self.get_parameter("output_file").value
        timeout = float(self.get_parameter("timeout_sec").value)
        max_age = float(self.get_parameter("max_age_sec").value)
        if not isinstance(output_name, str) or not output_name.strip():
            raise ValueError("output_file must be a nonempty file path")
        if not all(math.isfinite(v) and v > 0 for v in (timeout, max_age)):
            raise ValueError("timeout_sec and max_age_sec must be finite and positive")
        output = Path(output_name).expanduser().absolute()
        requested_at = self.get_clock().now().nanoseconds
        deadline = time.monotonic() + timeout
        last_reason = "TF has not arrived"
        self.get_logger().info(
            f"Waiting for fresh {BASE_FRAME} -> {TCP_FRAME}; keep the robot stopped. "
            f"Output: {output}")

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            try:
                transform = self.buffer.lookup_transform(BASE_FRAME, TCP_FRAME, Time())
            except TransformException as error:
                last_reason = str(error)
                continue
            stamp = transform.header.stamp
            stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
            # Require a dynamic update after this invocation, not cached/static TF.
            if stamp_ns <= requested_at or not 0.0 <= age <= max_age:
                last_reason = f"TF is not current (age={age:.3f}s); check feedback and clocks"
                continue
            translation = transform.transform.translation
            rotation = transform.transform.rotation
            position = dict(zip(("x", "y", "z"),
                                (translation.x, translation.y, translation.z)))
            quaternion = dict(zip(("x", "y", "z", "w"),
                                  (rotation.x, rotation.y, rotation.z, rotation.w)))
            if not all(math.isfinite(v) for v in (*position.values(), *quaternion.values())):
                raise ValueError("TF contains non-finite pose values")
            norm = math.sqrt(sum(v * v for v in quaternion.values()))
            if abs(norm - 1.0) > 0.01:
                raise ValueError(f"TF quaternion is not a unit quaternion (norm={norm})")
            quaternion = {axis: value / norm for axis, value in quaternion.items()}
            captured = datetime.now(timezone.utc)
            document = {
                "schema_version": 1,
                "captured_at_utc": captured.isoformat(),
                "source": "tf",
                "reference_frame": BASE_FRAME,
                "tcp_frame": TCP_FRAME,
                "units": {"position": "m", "orientation": "quaternion_xyzw"},
                "tf_stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
                "tf_age_sec": age,
                "position": position,
                "orientation": quaternion,
            }
            text = yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
            history = output.parent / "history" / (
                f"{output.stem}_{captured.strftime('%Y%m%dT%H%M%S_%fZ')}.yaml")
            atomic_write(history, text)
            atomic_write(output, text)
            self.get_logger().info(f"Saved start pose: {output}")
            self.get_logger().info(f"History: {history}")
            self.get_logger().info(f"Position (m): {position}; quaternion (x,y,z,w): {quaternion}")
            return
        raise TimeoutError(f"No fresh {BASE_FRAME} -> {TCP_FRAME} within {timeout}s: {last_reason}")


def main(args=None):
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(args=args)
    node = None
    result = 0
    try:
        node = CaptureStart()
        node.capture()
    except (KeyboardInterrupt, ExternalShutdownException):
        result = 130
    except Exception as error:
        if node is not None:
            node.get_logger().error(f"Capture failed; latest pose was not updated: {error}")
        else:
            print(f"Capture initialization failed: {error}", flush=True)
        result = 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
