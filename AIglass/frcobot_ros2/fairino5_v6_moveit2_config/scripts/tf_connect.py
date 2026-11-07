#!/usr/bin/env python3
"""Publish the FR5 camera TF chain from fr5_bonding_cell.urdf."""

import argparse
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster


DEFAULTS = {
    "urdf_package": "fairino5_v6_moveit2_config",
    "urdf_file": "urdf/fr5_bonding_cell.urdf",
    "base_frame": "base_link",
    "mount_frame": "camera_mount_link",
    "mount_joint": "base_to_camera_mount",
    "camera_frame": "zivid_link",
    "camera_joint": "base_to_zivid",
    "optical_frame": "zivid_optical_frame",
    "optical_joint": "zivid_to_optical",
}


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate TF configuration keys are not allowed")
        return super().construct_mapping(node, deep)


def load_config(path):
    data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    if not isinstance(data, dict) or set(data) != {"tf_connect"}:
        raise ValueError("Expected YAML root tf_connect with ros__parameters")
    node = data["tf_connect"]
    if not isinstance(node, dict) or set(node) != {"ros__parameters"}:
        raise ValueError("Expected tf_connect.ros__parameters")
    values = node["ros__parameters"]
    if not isinstance(values, dict):
        raise ValueError("ros__parameters must be a mapping")
    unknown = set(values) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown TF parameters: {', '.join(map(str, unknown))}")
    config = {**DEFAULTS, **values}
    for key in ("urdf_package", "urdf_file", "base_frame", "mount_frame",
                "mount_joint", "camera_frame", "camera_joint", "optical_frame",
                "optical_joint"):
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")
    frames = [config["base_frame"], config["mount_frame"],
              config["camera_frame"], config["optical_frame"]]
    if len(set(frames)) != len(frames):
        raise ValueError("base, mount, camera, and optical frames must be distinct")
    return config


def urdf_path(config):
    package_share = Path(get_package_share_directory(config["urdf_package"]))
    relative = Path(config["urdf_file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("urdf_file must be a relative path inside the package share")
    path = package_share / relative
    if not path.is_file():
        raise ValueError(f"FR5 camera URDF does not exist: {path}")
    return path


def fixed_joint(root, name, expected_parent, expected_child):
    joint = root.find(f"./joint[@name='{name}']")
    if joint is None:
        raise ValueError(f"URDF has no joint named {name}")
    if joint.get("type") != "fixed":
        raise ValueError(f"URDF joint {name} must be fixed")
    parent = joint.find("parent")
    child = joint.find("child")
    if (parent is None or child is None or parent.get("link") != expected_parent
            or child.get("link") != expected_child):
        raise ValueError(
            f"URDF joint {name} must connect {expected_parent} -> {expected_child}")
    origin = joint.find("origin")
    xyz = [0.0, 0.0, 0.0]
    rpy = [0.0, 0.0, 0.0]
    if origin is not None:
        for attr, target in (("xyz", xyz), ("rpy", rpy)):
            value = origin.get(attr)
            if value is not None:
                try:
                    parsed = [float(component) for component in value.split()]
                except ValueError as error:
                    raise ValueError(f"Invalid {attr} in URDF joint {name}") from error
                if len(parsed) != 3 or not all(math.isfinite(component) for component in parsed):
                    raise ValueError(f"URDF joint {name} {attr} must contain 3 finite values")
                target[:] = parsed
    return xyz, rpy


def quaternion_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def make_transform(parent, child, xyz, rpy):
    transform = TransformStamped()
    transform.header.frame_id = parent
    transform.child_frame_id = child
    (transform.transform.translation.x,
     transform.transform.translation.y,
     transform.transform.translation.z) = xyz
    qx, qy, qz, qw = quaternion_from_rpy(*rpy)
    (transform.transform.rotation.x,
     transform.transform.rotation.y,
     transform.transform.rotation.z,
     transform.transform.rotation.w) = qx, qy, qz, qw
    return transform


def load_camera_transforms(config, path):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ValueError(f"Invalid FR5 camera URDF: {error}") from error
    mount_xyz, mount_rpy = fixed_joint(
        root, config["mount_joint"], config["base_frame"], config["mount_frame"])
    base_xyz, base_rpy = fixed_joint(
        root, config["camera_joint"], config["base_frame"], config["camera_frame"])
    optical_xyz, optical_rpy = fixed_joint(
        root, config["optical_joint"], config["camera_frame"], config["optical_frame"])
    transforms = [
        make_transform(config["base_frame"], config["mount_frame"], mount_xyz, mount_rpy),
        make_transform(config["base_frame"], config["camera_frame"], base_xyz, base_rpy),
        make_transform(config["camera_frame"], config["optical_frame"], optical_xyz, optical_rpy),
    ]
    return transforms, (mount_xyz, mount_rpy, base_xyz, base_rpy,
                        optical_xyz, optical_rpy)


class TFConnect(Node):
    def __init__(self, config, path):
        super().__init__("tf_connect")
        transforms, details = load_camera_transforms(config, path)
        stamp = self.get_clock().now().to_msg()
        for transform in transforms:
            transform.header.stamp = stamp
        self.broadcaster = StaticTransformBroadcaster(self)
        self.broadcaster.sendTransform(transforms)
        mount_xyz, mount_rpy, base_xyz, base_rpy, optical_xyz, optical_rpy = details
        self.get_logger().info(
            f"Published FR5 camera TF from {path}: "
            f"{config['base_frame']} -> {config['mount_frame']} xyz={mount_xyz} m, "
            f"rpy={mount_rpy} rad; "
            f"{config['base_frame']} -> {config['camera_frame']} xyz={base_xyz} m, "
            f"rpy={base_rpy} rad; {config['camera_frame']} -> "
            f"{config['optical_frame']} xyz={optical_xyz} m, rpy={optical_rpy} rad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="TF YAML; defaults to this package's config/tf_config.yaml")
    args, ros_args = parser.parse_known_args()
    try:
        package_share = Path(get_package_share_directory("fairino5_v6_moveit2_config"))
        config_path = Path(args.config).expanduser() if args.config else package_share / "config/tf_config.yaml"
        config = load_config(config_path)
        path = urdf_path(config)
        # Validate the URDF before initializing ROS so configuration errors are clear.
        load_camera_transforms(config, path)
    except (OSError, ValueError, yaml.YAMLError, ET.ParseError) as error:
        parser.error(str(error))

    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(args=ros_args)
    node = None
    try:
        node = TFConnect(config, path)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
