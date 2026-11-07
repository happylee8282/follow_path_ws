#!/usr/bin/env python3
"""Add a hollow, dimensioned case to an existing MoveIt Planning Scene."""

from dataclasses import dataclass
import hashlib
import json
import math
import os

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, ObjectColor, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import SolidPrimitive


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]


def _vector(value, name, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    numbers = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in numbers):
        raise ValueError(f"{name} must contain finite numbers")
    return numbers


def case_boxes(settings):
    """Return case panels, camera support, and camera envelope boxes."""
    cx, cy = _vector(settings["center_xy_m"], "center_xy_m", 2)
    opening_cx, opening_cy = _vector(
        settings.get("base_opening_center_xy_m", settings["center_xy_m"]),
        "base_opening_center_xy_m", 2)
    width, depth = _vector(settings["outer_size_xy_m"], "outer_size_xy_m", 2)
    opening_x, opening_y = _vector(settings["base_opening_xy_m"], "base_opening_xy_m", 2)
    column_cx, column_cy = _vector(
        settings["camera_column_center_xy_m"], "camera_column_center_xy_m", 2)
    column_x, column_y = _vector(
        settings["camera_column_size_xy_m"], "camera_column_size_xy_m", 2)
    camera_cx, camera_cy, camera_cz = _vector(
        settings["camera_body_center_xyz_m"], "camera_body_center_xyz_m", 3)
    camera_x, camera_y, camera_z = _vector(
        settings["camera_body_size_xyz_m"], "camera_body_size_xyz_m", 3)
    yaw_deg = float(settings.get("yaw_deg", 0.0))
    if not math.isfinite(yaw_deg) or not math.isclose(
            yaw_deg / 90.0, round(yaw_deg / 90.0), abs_tol=1e-9):
        raise ValueError("yaw_deg must be a finite multiple of 90 degrees")
    quarter_turns = round(yaw_deg / 90.0) % 4
    wall = float(settings["wall_thickness_m"])
    floor_top = float(settings["floor_top_z_m"])
    roof_top = float(settings["roof_top_z_m"])
    column_bottom = float(settings["camera_column_bottom_z_m"])
    if not all(math.isfinite(v) for v in (
            wall, floor_top, roof_top, column_bottom, camera_cx, camera_cy, camera_cz,
            camera_x, camera_y, camera_z)):
        raise ValueError("Case heights and wall thickness must be finite")
    inner_x, inner_y = width - 2 * wall, depth - 2 * wall
    inner_x_min, inner_x_max = cx - inner_x / 2, cx + inner_x / 2
    inner_y_min, inner_y_max = cy - inner_y / 2, cy + inner_y / 2
    opening_x_min, opening_x_max = opening_cx - opening_x / 2, opening_cx + opening_x / 2
    opening_y_min, opening_y_max = opening_cy - opening_y / 2, opening_cy + opening_y / 2
    if (wall <= 0 or min(inner_x, inner_y) <= 0 or
            min(opening_x, opening_y) <= 0 or
            opening_x_min <= inner_x_min or opening_x_max >= inner_x_max or
            opening_y_min <= inner_y_min or opening_y_max >= inner_y_max or
            roof_top - floor_top <= 2 * wall or
            min(column_x, column_y, camera_x, camera_y, camera_z) <= 0 or
            not floor_top <= column_bottom < roof_top):
        raise ValueError("Case dimensions or base opening are inconsistent")

    height = roof_top - floor_top
    mid_z = (floor_top + roof_top) / 2
    floor_z = floor_top - wall / 2
    x_negative_strip = opening_x_min - inner_x_min
    x_positive_strip = inner_x_max - opening_x_max
    y_negative_strip = opening_y_min - inner_y_min
    y_positive_strip = inner_y_max - opening_y_max
    boxes = [
        Box("x_negative_wall", (cx - (width - wall) / 2, cy, mid_z), (wall, depth, height)),
        Box("x_positive_wall", (cx + (width - wall) / 2, cy, mid_z), (wall, depth, height)),
        Box("y_negative_wall", (cx, cy - (depth - wall) / 2, mid_z), (inner_x, wall, height)),
        Box("y_positive_wall", (cx, cy + (depth - wall) / 2, mid_z), (inner_x, wall, height)),
        Box("roof", (cx, cy, roof_top - wall / 2), (inner_x, inner_y, wall)),
        Box("floor_x_negative", ((inner_x_min + opening_x_min) / 2, cy, floor_z),
            (x_negative_strip, inner_y, wall)),
        Box("floor_x_positive", ((opening_x_max + inner_x_max) / 2, cy, floor_z),
            (x_positive_strip, inner_y, wall)),
        Box("floor_y_negative", (opening_cx, (inner_y_min + opening_y_min) / 2, floor_z),
            (opening_x, y_negative_strip, wall)),
        Box("floor_y_positive", (opening_cx, (opening_y_max + inner_y_max) / 2, floor_z),
            (opening_x, y_positive_strip, wall)),
        Box("camera_column", (column_cx, column_cy, (column_bottom + roof_top) / 2),
            (column_x, column_y, roof_top - column_bottom)),
        # Axis-aligned envelope for the camera body, rear connector and cable bend.
        Box("camera_body_envelope", (camera_cx, camera_cy, camera_cz),
            (camera_x, camera_y, camera_z)),
    ]
    rotated = []
    for box in boxes:
        x, y, z = box.center
        dx, dy = x - opening_cx, y - opening_cy
        if quarter_turns == 1:
            dx, dy = -dy, dx
        elif quarter_turns == 2:
            dx, dy = -dx, -dy
        elif quarter_turns == 3:
            dx, dy = dy, -dx
        sx, sy, sz = box.size
        if quarter_turns % 2:
            sx, sy = sy, sx
        rotated.append(Box(box.name, (opening_cx + dx, opening_cy + dy, z), (sx, sy, sz)))
    return rotated


def case_geometry_sha256(obj):
    """Fingerprint the case dimensions and placement, excluding changing ROS stamps."""
    if len(obj.primitives) != len(obj.primitive_poses):
        raise ValueError("Case primitive and pose counts differ")
    geometry = {
        "frame_id": obj.header.frame_id,
        "id": obj.id,
        "boxes": [
            {"type": primitive.type, "dimensions": list(primitive.dimensions),
             "position": [pose.position.x, pose.position.y, pose.position.z],
             "orientation": [pose.orientation.x, pose.orientation.y,
                             pose.orientation.z, pose.orientation.w]}
            for primitive, pose in zip(obj.primitives, obj.primitive_poses)
        ],
    }
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()


class CaseObstacle(Node):
    def __init__(self):
        super().__init__("case_obstacle")
        defaults = {
            "frame_id": "base_link", "object_id": "fr5_case", "center_xy_m": [0.0, 0.0],
            "base_opening_center_xy_m": [0.0, 0.0],
            "yaw_deg": 0.0,
            "outer_size_xy_m": [1.2, 1.2], "floor_top_z_m": 0.0, "roof_top_z_m": 1.0,
            "wall_thickness_m": 0.015, "base_opening_xy_m": [0.20, 0.20],
            "camera_column_center_xy_m": [-0.71, 0.0],
            "camera_column_size_xy_m": [0.10002, 0.10002],
            "camera_column_bottom_z_m": 0.466021,
            "camera_body_center_xyz_m": [-0.639249985, -0.000583638, 0.517492529],
            "camera_body_size_xyz_m": [0.19, 0.15, 0.13],
            "display_alpha": 0.22, "service_timeout_sec": 15.0, "operation": "add",
        }
        for name, default in defaults.items():
            self.declare_parameter(name, default)

    def value(self, name):
        return self.get_parameter(name).value

    def call(self, kind, service_name, request, timeout):
        client = self.create_client(kind, service_name)
        try:
            if not client.wait_for_service(timeout_sec=timeout):
                domain = os.environ.get("ROS_DOMAIN_ID", "0")
                raise TimeoutError(
                    f"MoveIt service unavailable: {service_name} "
                    f"(ROS_DOMAIN_ID={domain}). Start a MoveIt move_group in this "
                    "domain before running case_obstacle.launch.py. Run "
                    "demo_gripper.launch.py first; this workflow uses domain 119."
                )
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
            if not future.done() or future.result() is None:
                raise TimeoutError(f"MoveIt service timed out: {service_name}")
            return future.result()
        finally:
            self.destroy_client(client)

    def apply(self):
        operation = self.value("operation")
        if operation not in ("add", "remove"):
            raise ValueError("operation must be add or remove")
        frame_id, object_id = self.value("frame_id"), self.value("object_id")
        if frame_id != "base_link" or object_id != "fr5_case":
            raise ValueError("The case requires frame_id=base_link and object_id=fr5_case")
        timeout = float(self.value("service_timeout_sec"))
        alpha = float(self.value("display_alpha"))
        if not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("service_timeout_sec and display_alpha must be positive and finite")
        obj = CollisionObject()
        obj.header.frame_id = frame_id
        obj.id = object_id
        obj.operation = CollisionObject.ADD if operation == "add" else CollisionObject.REMOVE
        boxes = []
        if operation == "add":
            settings = {name: self.value(name) for name in (
                "center_xy_m", "base_opening_center_xy_m", "yaw_deg", "outer_size_xy_m",
                "floor_top_z_m", "roof_top_z_m",
                "wall_thickness_m", "base_opening_xy_m",
                "camera_column_center_xy_m", "camera_column_size_xy_m",
                "camera_column_bottom_z_m", "camera_body_center_xyz_m",
                "camera_body_size_xyz_m")}
            boxes = case_boxes(settings)
            for box in boxes:
                primitive = SolidPrimitive()
                primitive.type = SolidPrimitive.BOX
                primitive.dimensions = list(box.size)
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = box.center
                pose.orientation.w = 1.0
                obj.primitives.append(primitive)
                obj.primitive_poses.append(pose)
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.collision_objects.append(obj)
        if operation == "add":
            color = ObjectColor()
            color.id = object_id
            color.color.r, color.color.g, color.color.b, color.color.a = 0.25, 0.65, 0.95, alpha
            scene.object_colors.append(color)
        response = self.call(ApplyPlanningScene, "/apply_planning_scene",
                             ApplyPlanningScene.Request(scene=scene), timeout)
        if not response.success:
            raise RuntimeError("MoveIt rejected the case Planning Scene update")
        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        observed = self.call(GetPlanningScene, "/get_planning_scene", query, timeout)
        matches = [item for item in observed.scene.world.collision_objects if item.id == object_id]
        if operation == "add" and (len(matches) != 1 or len(matches[0].primitives) != len(boxes)):
            raise RuntimeError("Case was applied but could not be verified in MoveIt's Planning Scene")
        if operation == "remove" and matches:
            raise RuntimeError("Case removal was not reflected in MoveIt's Planning Scene")
        self.get_logger().info(
            f"{operation.upper()} {object_id}: {len(boxes)} collision boxes in {frame_id}; "
            "Planning Scene verified")


def main(args=None):
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(args=args)
    node = CaseObstacle()
    try:
        node.apply()
    except Exception as error:
        node.get_logger().error(str(error))
        raise SystemExit(1) from error
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
