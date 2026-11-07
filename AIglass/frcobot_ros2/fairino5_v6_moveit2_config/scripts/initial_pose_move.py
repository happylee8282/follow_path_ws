#!/usr/bin/env python3
"""Plan and move the FR5 to a saved joint pose. --plan-only does not execute."""

import argparse
import math
import os
from pathlib import Path
import signal
import time
import xml.etree.ElementTree as ET

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from action_msgs.msg import GoalStatus
from controller_manager_msgs.srv import ListControllers
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetStateValidity
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
import yaml


JOINTS = [f"j{i}" for i in range(1, 7)]


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate YAML keys are not allowed")
        return super().construct_mapping(node, deep=deep)


def load_pose(path):
    data = yaml.load(path.read_text(), Loader=UniqueKeyLoader)
    if (not isinstance(data, dict) or data.get("schema_version") != 1
            or data.get("kind") != "fr5_initial_joint_pose"
            or data.get("units") != "rad"
            or data.get("planning_group") != "fairino5_v6_group"):
        raise ValueError("Use a file created by initial_pose_save (FR5 joint pose in radians)")
    values = data.get("joint_positions")
    if not isinstance(values, dict) or set(values) != set(JOINTS):
        raise ValueError("The file must contain exactly j1..j6")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values.values()):
        raise ValueError("Joint positions must be finite numbers")
    return {j: float(values[j]) for j in JOINTS}


class InitialPoseMove(Node):
    def __init__(self):
        super().__init__("initial_pose_move")
        self.positions = None
        self.state_stamp_ns = 0
        self.received_at = 0.0
        self.action_handle = None
        self.goal_response = None
        self.goal_result = None
        self.create_subscription(JointState, "/joint_states", self.on_state,
                                 qos_profile_sensor_data)
        self.action = ActionClient(self, MoveGroup, "/move_action")

    def on_state(self, message):
        if len(message.name) != len(message.position) or len(set(message.name)) != len(message.name):
            return
        values = dict(zip(message.name, message.position))
        if not all(j in values and math.isfinite(values[j]) for j in JOINTS):
            return
        stamp_ns = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp_ns) / 1e9
        if not 0.0 <= age <= 0.5:
            return
        self.positions = {j: float(values[j]) for j in JOINTS}
        self.state_stamp_ns = stamp_ns
        self.received_at = time.monotonic()

    def fresh(self):
        age = (self.get_clock().now().nanoseconds - self.state_stamp_ns) / 1e9
        return self.positions is not None and 0.0 <= age <= 0.5 and time.monotonic() - self.received_at <= 0.5

    def wait(self, future, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not future.done() or future.result() is None:
            raise TimeoutError("ROS response timed out")
        return future.result()

    def parameter(self, node_name, name):
        client = self.create_client(GetParameters, f"/{node_name}/get_parameters")
        try:
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError(f"{node_name} parameter service is unavailable")
            reply = self.wait(client.call_async(GetParameters.Request(names=[name])), 5)
            if len(reply.values) != 1:
                raise RuntimeError(f"Missing {node_name}.{name}")
            return reply.values[0]
        finally:
            self.destroy_client(client)

    def check_model(self, target):
        description = self.parameter("move_group", "robot_description")
        if description.type != ParameterType.PARAMETER_STRING:
            raise RuntimeError("MoveIt robot_description is unavailable")
        robot = ET.fromstring(description.string_value)
        links = {link.get("name") for link in robot.findall("link")}
        if not {"base_link", "fr5_tool_tcp"}.issubset(links):
            raise ValueError("Run demo_gripper.launch.py with the dispenser model")
        joints = {joint.get("name"): joint for joint in robot.findall("joint")}
        for name, value in target.items():
            joint = joints.get(name)
            if joint is None or joint.get("type") != "revolute":
                raise ValueError(f"Expected FR5 revolute joint {name}")
            limit = joint.find("limit")
            if limit is None:
                raise ValueError(f"Missing joint limits for {name}")
            lower, upper = float(limit.get("lower")), float(limit.get("upper"))
            if not math.isfinite(lower) or not math.isfinite(upper) or not lower <= value <= upper:
                raise ValueError(f"{name}={value} rad is outside [{lower}, {upper}]")

    def check_execution(self):
        permission = self.parameter("move_group", "allow_trajectory_execution")
        if permission.type != ParameterType.PARAMETER_BOOL or not permission.bool_value:
            raise RuntimeError("MoveIt execution is disabled (read_only); no motion goal sent")
        client = self.create_client(ListControllers, "/controller_manager/list_controllers")
        try:
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError("Controller manager is unavailable")
            reply = self.wait(client.call_async(ListControllers.Request()), 5)
            active = {controller.name for controller in reply.controller if controller.state == "active"}
            if not {"fairino5_controller", "joint_state_broadcaster"}.issubset(active):
                raise RuntimeError("Both FR5 controllers must be active; no motion goal sent")
        finally:
            self.destroy_client(client)

    def check_goal_state_validity(self, target):
        """Reject a colliding saved pose before asking MoveIt to plan or execute."""
        client = self.create_client(GetStateValidity, "/check_state_validity")
        try:
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError("MoveIt state-validity service is unavailable")
            request = GetStateValidity.Request()
            request.group_name = "fairino5_v6_group"
            request.robot_state = RobotState()
            request.robot_state.is_diff = False
            request.robot_state.joint_state.name = list(JOINTS)
            request.robot_state.joint_state.position = [target[joint] for joint in JOINTS]
            reply = self.wait(client.call_async(request), 5)
            if reply.valid:
                return
            contacts = sorted(
                f"{contact.contact_body_1} <-> {contact.contact_body_2}"
                for contact in reply.contacts)
            detail = "; ".join(contacts) if contacts else "MoveIt reported no contact pair"
            raise RuntimeError(
                "Saved initial pose is invalid in the current Planning Scene "
                f"(usually a collision): {detail}")
        finally:
            self.destroy_client(client)

    def cancel_pending(self):
        """Resolve delayed acceptance and wait for cancellation/terminal result."""
        if self.goal_response is None:
            return
        try:
            if self.action_handle is None:
                self.action_handle = self.wait(self.goal_response, 5)
            if not self.action_handle.accepted:
                return
            if self.goal_result is None:
                self.goal_result = self.action_handle.get_result_async()
            if self.goal_result.done():
                return
            reply = self.wait(self.action_handle.cancel_goal_async(), 5)
            if not reply.goals_canceling and not self.goal_result.done():
                raise RuntimeError("MoveIt did not acknowledge cancellation")
            result = self.wait(self.goal_result, 5)
            self.get_logger().warn(f"Goal terminated after cancellation request: status={result.status}")
        except Exception as error:
            self.get_logger().error(
                f"Could not confirm goal termination: {error}. Check actual robot motion before retrying.")

    def move(self, target, scale, plan_only, timeout):
        self.check_model(target)
        self.check_goal_state_validity(target)
        if not plan_only:
            self.check_execution()
        if not self.action.wait_for_server(timeout_sec=10):
            raise RuntimeError("MoveIt /move_action is unavailable")
        deadline = time.monotonic() + 10
        while not self.fresh() and rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not self.fresh():
            raise RuntimeError("No fresh six-joint feedback; no goal sent")

        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = "fairino5_v6_group"
        request.pipeline_id = "ompl"
        request.num_planning_attempts = 1
        request.allowed_planning_time = 5.0
        request.max_velocity_scaling_factor = scale
        request.max_acceleration_scaling_factor = scale
        request.start_state.is_diff = True
        request.workspace_parameters.header.frame_id = "base_link"
        for axis in "xyz":
            setattr(request.workspace_parameters.min_corner, axis, -2.0)
            setattr(request.workspace_parameters.max_corner, axis, 2.0)
        request.goal_constraints = [Constraints(
            name="saved_initial_pose",
            joint_constraints=[JointConstraint(
                joint_name=j, position=target[j], tolerance_above=0.001,
                tolerance_below=0.001, weight=1.0) for j in JOINTS])]
        goal.planning_options.plan_only = plan_only
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        self.get_logger().info(f"{'PLAN ONLY' if plan_only else 'PLAN AND EXECUTE'}: {target}; scale={scale}")
        self.goal_response = self.action.send_goal_async(goal)
        self.action_handle = self.wait(self.goal_response, 10)
        if not self.action_handle.accepted:
            raise RuntimeError("MoveIt rejected the goal")
        self.goal_result = self.action_handle.get_result_async()
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not self.goal_result.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if not plan_only and not self.fresh():
                raise RuntimeError("Joint feedback became stale during execution")
        response = self.wait(self.goal_result, 0)
        if (response.status != GoalStatus.STATUS_SUCCEEDED
                or response.result.error_code.val != MoveItErrorCodes.SUCCESS):
            raise RuntimeError(f"MoveIt failed: status={response.status}, code={response.result.error_code.val}")
        if plan_only:
            self.get_logger().info("Plan succeeded; no trajectory was executed")
            return
        # Verify new feedback after the action result, not a cached pre-motion state.
        verified_after = self.get_clock().now().nanoseconds
        deadline = time.monotonic() + 3
        error = math.inf
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.fresh() and self.state_stamp_ns > verified_after:
                error = max(abs(self.positions[j] - target[j]) for j in JOINTS)
                if error <= 0.01:
                    self.get_logger().info(f"Returned to initial pose; max joint error={error:.6f} rad")
                    return
        raise RuntimeError(f"Action finished but final pose was not verified; max error={error} rad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=str(Path.cwd() / "captures" / "initial_pose.yaml"))
    parser.add_argument("--scale", type=float, default=0.05)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="Maximum seconds after MoveIt accepts the goal")
    args, ros_args = parser.parse_known_args()
    if not math.isfinite(args.scale) or not 0 < args.scale <= 1:
        parser.error("--scale must be in (0,1]")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    try:
        path = Path(args.file).expanduser().absolute()
        target = load_pose(path)
    except Exception as error:
        parser.error(str(error))
    # Keep ROS alive while handling interruption so cancellation can be sent.
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = InitialPoseMove()
    result = 0
    try:
        node.get_logger().info(f"Initial pose file: {path}")
        node.move(target, args.scale, args.plan_only, args.timeout)
    except KeyboardInterrupt:
        node.cancel_pending()
        result = 130
    except Exception as error:
        node.get_logger().error(str(error))
        node.cancel_pending()
        result = 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
