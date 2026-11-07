#!/usr/bin/env python3
"""One-shot joint/EE topics -> MoveIt. Default: plan only; --execute enables motion."""
import argparse
import copy
import json
import math
import os
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from action_msgs.msg import GoalStatus
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, PositionConstraint, OrientationConstraint
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String

JOINTS = [f"j{i}" for i in range(1, 7)]


class GoalBridge(Node):
    def __init__(self, execute, scale):
        super().__init__("fr5_goal_bridge")
        self.execute, self.scale = execute, scale
        self.positions, self.received = {}, 0.0
        self.pending, self.busy = None, False
        self.result_pub = self.create_publisher(String, "/fr5/goal_result", 10)
        self.create_subscription(JointState, "/joint_states", self.state, qos_profile_sensor_data)
        self.create_subscription(JointState, "/fr5/joint_goal", self.enqueue, 1)
        self.create_subscription(PoseStamped, "/fr5/ee_goal", self.enqueue, 1)
        self.action = ActionClient(self, MoveGroup, "/move_action")
        self.params = self.create_client(GetParameters, "/move_group/get_parameters")
        self.controllers = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self.get_logger().info(
            f"Ready: {'PLAN AND EXECUTE' if execute else 'PLAN ONLY'}; scale={scale}; "
            "EE = wrist3_link in base_link, metres/quaternion; joints = absolute radians")

    def report(self, status, detail):
        payload = json.dumps({"status": status, "detail": detail}, ensure_ascii=False)
        self.result_pub.publish(String(data=payload))
        self.get_logger().info(payload)

    def state(self, msg):
        values = dict(zip(msg.name, msg.position))
        if all(j in values and math.isfinite(values[j]) for j in JOINTS):
            self.positions = {j: values[j] for j in JOINTS}
            self.received = time.monotonic()

    def enqueue(self, msg):
        if self.busy:
            self.report("rejected", "Busy; wait for the previous result. Goals are not queued.")
            return
        self.busy, self.pending = True, msg

    def wait(self, future, timeout):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done() or future.result() is None:
            raise TimeoutError("ROS response timed out; execution state may be unknown")
        return future.result()

    def constraints(self, msg):
        if time.monotonic() - self.received > 2.0:
            raise ValueError("Fresh six-joint feedback is required")
        constraints = Constraints(name="topic_goal")
        if isinstance(msg, JointState):
            if (not msg.name or len(msg.name) != len(msg.position)
                    or len(set(msg.name)) != len(msg.name)
                    or not set(msg.name).issubset(JOINTS)
                    or not all(math.isfinite(v) for v in msg.position)
                    or msg.velocity or msg.effort):
                raise ValueError("Provide unique j1..j6 names and finite positions only (absolute rad)")
            target = dict(self.positions)
            target.update(zip(msg.name, msg.position))
            constraints.joint_constraints = [
                JointConstraint(joint_name=j, position=target[j], tolerance_above=0.001,
                                tolerance_below=0.001, weight=1.0) for j in JOINTS]
        else:
            if msg.header.frame_id != "base_link":
                raise ValueError("EE frame_id must be base_link; target link is wrist3_link")
            pose = copy.deepcopy(msg.pose)
            p, q = pose.position, pose.orientation
            if not all(math.isfinite(v) for v in [p.x, p.y, p.z, q.x, q.y, q.z, q.w]):
                raise ValueError("Pose must contain finite values")
            norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
            if abs(norm - 1.0) > 0.01:
                raise ValueError("Provide a unit quaternion (x,y,z,w), not Euler angles")
            q.x, q.y, q.z, q.w = q.x/norm, q.y/norm, q.z/norm, q.w/norm
            position = PositionConstraint(link_name="wrist3_link", weight=1.0)
            position.header.frame_id = "base_link"
            position.constraint_region.primitives = [
                SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.001])]
            position.constraint_region.primitive_poses = [pose]
            orientation = OrientationConstraint(
                link_name="wrist3_link", orientation=q, weight=1.0,
                absolute_x_axis_tolerance=0.01, absolute_y_axis_tolerance=0.01,
                absolute_z_axis_tolerance=0.01)
            orientation.header.frame_id = "base_link"
            constraints.position_constraints = [position]
            constraints.orientation_constraints = [orientation]
        return constraints

    def process(self, msg):
        constraints = self.constraints(msg)
        if not self.action.wait_for_server(timeout_sec=5.0):
            raise ValueError("MoveIt /move_action is unavailable")
        if self.execute:
            if not self.params.wait_for_service(timeout_sec=5.0):
                raise ValueError("Cannot check MoveIt execution permission")
            reply = self.wait(self.params.call_async(
                GetParameters.Request(names=["allow_trajectory_execution"])), 5.0)
            if not reply.values or not reply.values[0].bool_value:
                raise ValueError("MoveIt execution disabled (read_only); no goal was sent")
            if not self.controllers.wait_for_service(timeout_sec=5.0):
                raise ValueError("Controller manager unavailable")
            reply = self.wait(self.controllers.call_async(ListControllers.Request()), 5.0)
            active = {c.name for c in reply.controller if c.state == "active"}
            if not {"fairino5_controller", "joint_state_broadcaster"}.issubset(active):
                raise ValueError("Both FR5 controllers must be active")
        # Refresh partial joint targets after readiness checks.
        constraints = self.constraints(msg)
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name, request.pipeline_id = "fairino5_v6_group", "ompl"
        request.num_planning_attempts, request.allowed_planning_time = 1, 5.0
        request.max_velocity_scaling_factor = self.scale
        request.max_acceleration_scaling_factor = self.scale
        request.start_state.is_diff = True
        request.workspace_parameters.header.frame_id = "base_link"
        for axis in "xyz":
            setattr(request.workspace_parameters.min_corner, axis, -2.0)
            setattr(request.workspace_parameters.max_corner, axis, 2.0)
        request.goal_constraints = [constraints]
        goal.planning_options.plan_only = not self.execute
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        self.report("submitted", "plan_and_execute" if self.execute else "plan_only")
        handle = self.wait(self.action.send_goal_async(goal), 10.0)
        if not handle.accepted:
            raise ValueError("MoveIt rejected the goal")
        try:
            response = self.wait(handle.get_result_async(), 120.0)
        except TimeoutError:
            handle.cancel_goal_async()
            rclpy.spin_once(self, timeout_sec=0.2)
            raise
        code = response.result.error_code.val
        if response.status != GoalStatus.STATUS_SUCCEEDED or code != 1:
            raise ValueError(f"MoveIt failed: action_status={response.status}, error_code={code}")
        self.report("executed" if self.execute else "planned", f"MoveIt error_code={code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Execute accepted plans on the active hardware")
    parser.add_argument("--scale", type=float, default=0.05, help="Velocity and acceleration scaling (0,1]")
    args, ros_args = parser.parse_known_args()
    if not math.isfinite(args.scale) or not 0.0 < args.scale <= 1.0:
        parser.error("--scale must be in (0,1]")
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(args=ros_args)
    node = GoalBridge(args.execute, args.scale)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.pending is not None:
                msg, node.pending = node.pending, None
                try:
                    node.process(msg)
                except ValueError as error:
                    node.report("failed", str(error))
                except Exception as error:
                    node.report("unknown", f"{error}; bridge exiting. Check robot before restarting.")
                    break
                finally:
                    node.busy = False
    except KeyboardInterrupt:
        pass
    finally:
        # This node is a command client, not an emergency-stop controller.
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
