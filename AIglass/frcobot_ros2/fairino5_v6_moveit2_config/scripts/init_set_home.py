#!/usr/bin/env python3
"""Home services: move (or plan) to the saved init_set joint pose through MoveIt.

  /fr5/home       std_srvs/Trigger  plan and execute to init_set
  /fr5/home/plan  std_srvs/Trigger  plan only, no motion

With --once it offers no services: it moves to init_set once, prints the result and
exits (0 = at init_set). Ctrl+C cancels the MoveIt goal, which stops the motion.

init_set_file is re-read on every call. Home moves apply no joint corridor: the
robot may start anywhere and MoveIt plans within the URDF joint limits only, so a
pose that execute_path would refuse can still be brought back to init_set.
"""
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from action_msgs.msg import GoalStatus
from controller_manager_msgs.srv import ListControllers
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from init_set import JOINTS, missing_init_set_message, parse_init_set

PACKAGE = Path("src/frcobot_ros2/fairino5_v6_moveit2_config")
DEFAULTS = {
    "init_set_file": str(Path.cwd() / PACKAGE / "config/init_set.yaml"),
    "scale": 0.05,
    "arrival_tolerance_rad": 0.01,
    "state_max_age_sec": 0.5,
    "settle_sec": 0.5,
    "planning_time_sec": 10.0,
    "result_timeout_sec": 120.0,
}


class HomeError(Exception):
    """A refused or failed home request; the robot state is known."""


class InitSetHome(Node):
    def __init__(self, serve=True):
        super().__init__("init_set_home" if serve else "init_set_home_once")
        for name, value in DEFAULTS.items():
            self.declare_parameter(name, value)
        scale = self.value("scale")
        if not math.isfinite(scale) or not 0.0 < scale <= 1.0:
            raise ValueError("scale must be in (0, 1]")
        group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.positions, self.received = None, 0.0
        self.create_subscription(JointState, "/joint_states", self.on_state,
                                 qos_profile_sensor_data, callback_group=group)
        self.action = ActionClient(self, MoveGroup, "/move_action", callback_group=group)
        self.params = self.create_client(GetParameters, "/move_group/get_parameters",
                                         callback_group=group)
        self.controllers = self.create_client(ListControllers, "/controller_manager/list_controllers",
                                              callback_group=group)
        self.active_handle = None
        if not serve:
            return
        self.create_service(Trigger, "/fr5/home", lambda request, response: self.on_home(response, True),
                            callback_group=group)
        self.create_service(Trigger, "/fr5/home/plan", lambda request, response: self.on_home(response, False),
                            callback_group=group)
        self.get_logger().info(f"Ready: /fr5/home (move), /fr5/home/plan (plan only); scale={scale}; "
                               f"init_set_file={self.value('init_set_file')}")

    def value(self, name):
        return self.get_parameter(name).value

    def on_state(self, message):
        values = dict(zip(message.name, message.position))
        if all(j in values and math.isfinite(values[j]) for j in JOINTS):
            self.positions = {j: float(values[j]) for j in JOINTS}
            self.received = time.monotonic()

    def current(self, wait_sec=2.0):
        """Latest joints no older than state_max_age_sec, waiting briefly for a fresh sample."""
        deadline = time.monotonic() + wait_sec
        while self.positions is None or time.monotonic() - self.received > self.value("state_max_age_sec"):
            if time.monotonic() >= deadline:
                raise HomeError("Fresh six-joint /joint_states feedback is unavailable")
            time.sleep(0.02)
        return dict(self.positions)

    @staticmethod
    def wait(future, timeout, what):
        done = threading.Event()
        future.add_done_callback(lambda _future: done.set())
        if not done.wait(timeout) or future.result() is None:
            raise TimeoutError(f"{what} timed out")
        return future.result()

    def on_home(self, response, execute):
        if not self.lock.acquire(blocking=False):
            response.success, response.message = False, "Busy with another home request"
            return response
        try:
            result = self.home(execute)
            response.success, response.message = True, json.dumps(result)
        except HomeError as error:
            response.success, response.message = False, str(error)
        except Exception as error:
            # Motion may have started; the caller must check the robot.
            response.success = False
            response.message = f"UNKNOWN: {error}; check the robot before retrying"
        finally:
            self.lock.release()
        self.get_logger().info(f"home({'execute' if execute else 'plan'}): "
                               f"{response.success} {response.message}")
        return response

    def home(self, execute):
        path = Path(self.value("init_set_file")).expanduser().absolute()
        if not path.is_file():
            raise HomeError(missing_init_set_message(path))
        try:
            # No corridor: home must work from any pose, including one execute_path refuses.
            target = parse_init_set(path.read_bytes(), path)
        except ValueError as error:
            raise HomeError(str(error)) from error
        current = self.current()
        error = max(abs(current[j] - target[j]) for j in JOINTS)
        if error <= self.value("arrival_tolerance_rad"):
            return {"status": "ALREADY_AT_INIT_SET", "joint_error_rad": error}
        if execute:
            self.require_execution()
        goal = self.goal(target, execute)
        if not self.action.wait_for_server(timeout_sec=5.0):
            raise HomeError("MoveIt /move_action is unavailable")
        handle = self.wait(self.action.send_goal_async(goal), 10.0, "MoveIt goal response")
        if not handle.accepted:
            raise HomeError("MoveIt rejected the home goal")
        self.active_handle = handle
        try:
            reply = self.wait(handle.get_result_async(), self.value("result_timeout_sec"), "MoveIt result")
        except TimeoutError:
            handle.cancel_goal_async()
            raise
        finally:
            self.active_handle = None
        code = reply.result.error_code.val
        if reply.status != GoalStatus.STATUS_SUCCEEDED or code != MoveItErrorCodes.SUCCESS:
            raise HomeError(f"MoveIt failed: action_status={reply.status}, error_code={code}")
        if not execute:
            return {"status": "PLANNED", "start_joint_error_rad": error}
        time.sleep(self.value("settle_sec"))
        final = self.current()
        errors = {j: abs(final[j] - target[j]) for j in JOINTS}
        if max(errors.values()) > self.value("arrival_tolerance_rad"):
            raise HomeError(f"Ended {max(errors.values()):.6f} rad from init_set: {errors}")
        return {"status": "AT_INIT_SET", "final_joint_error_rad": max(errors.values())}

    def require_execution(self):
        for client, name in ((self.params, "MoveIt parameters"), (self.controllers, "controller manager")):
            if not client.wait_for_service(timeout_sec=5.0):
                raise HomeError(f"{name} unavailable")
        reply = self.wait(self.params.call_async(
            GetParameters.Request(names=["allow_trajectory_execution"])), 5.0, "MoveIt parameters")
        if not reply.values or not reply.values[0].bool_value:
            raise HomeError("MoveIt execution disabled (read_only); no goal was sent")
        reply = self.wait(self.controllers.call_async(ListControllers.Request()), 5.0, "controller list")
        active = {c.name for c in reply.controller if c.state == "active"}
        if not {"fairino5_controller", "joint_state_broadcaster"}.issubset(active):
            raise HomeError("fairino5_controller and joint_state_broadcaster must be active")

    def goal(self, target, execute):
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name, request.pipeline_id = "fairino5_v6_group", "ompl"
        request.num_planning_attempts = 3
        request.allowed_planning_time = self.value("planning_time_sec")
        request.max_velocity_scaling_factor = self.value("scale")
        request.max_acceleration_scaling_factor = self.value("scale")
        request.start_state.is_diff = True
        request.workspace_parameters.header.frame_id = "base_link"
        for axis in "xyz":
            setattr(request.workspace_parameters.min_corner, axis, -2.0)
            setattr(request.workspace_parameters.max_corner, axis, 2.0)
        request.goal_constraints = [Constraints(name="init_set", joint_constraints=[
            JointConstraint(joint_name=j, position=target[j], tolerance_above=0.001,
                            tolerance_below=0.001, weight=1.0) for j in JOINTS])]
        goal.planning_options.plan_only = not execute
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        return goal


def run_once():
    """Move to init_set once; returns the process exit code."""
    rclpy.init()
    node = InitSetHome(serve=False)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    code = 1
    try:
        result = node.home(True)
        print(f"HOME OK: {json.dumps(result)}", flush=True)
        code = 0
    except HomeError as error:
        print(f"HOME REFUSED: {error}", flush=True)
    except KeyboardInterrupt:
        handle = node.active_handle
        if handle is not None:
            done = threading.Event()
            handle.cancel_goal_async().add_done_callback(lambda _future: done.set())
            done.wait(5.0)
            print("HOME CANCELLED: MoveIt goal cancelled; check the robot", flush=True)
        else:
            print("HOME CANCELLED before any motion goal", flush=True)
    except Exception as error:
        print(f"HOME UNKNOWN: {error}; check the robot before retrying", flush=True)
    finally:
        # Stop the spin thread before tearing down the node and context.
        rclpy.try_shutdown()
        spinner.join(timeout=5.0)
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
    return code


def main():
    os.environ["ROS_DOMAIN_ID"] = "119"
    if "--once" in sys.argv[1:]:
        sys.exit(run_once())
    rclpy.init()
    node = InitSetHome()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        # A service client, not an emergency stop: an accepted MoveIt goal may keep running.
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
