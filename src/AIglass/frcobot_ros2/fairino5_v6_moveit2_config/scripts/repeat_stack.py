"""Start and stop one real FR5 ROS stack for a measured path cycle."""

import os
from pathlib import Path
import signal
import subprocess
import time


PACKAGE = "fairino5_v6_moveit2_config"


def wait_for_graph(present, timeout_sec, stop, process=None):
    """Wait for a fresh real-controller action, planning scene, and joint feedback."""
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from control_msgs.action import FollowJointTrajectory
    from moveit_msgs.srv import ApplyPlanningScene
    from sensor_msgs.msg import JointState

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("repeat_stack_probe")
    scene = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    action = ActionClient(node, FollowJointTrajectory,
                          "/fairino5_controller/follow_joint_trajectory")
    last_joints = [None]

    def on_joints(message):
        if all(name in message.name for name in ("j1", "j2", "j3", "j4", "j5", "j6")):
            last_joints[0] = time.monotonic()

    subscription = node.create_subscription(
        JointState, "/joint_states", on_joints, qos_profile_sensor_data)
    deadline = time.monotonic() + timeout_sec
    try:
        while time.monotonic() < deadline:
            if stop():
                raise InterruptedError("Robot-stack startup interrupted")
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"demo_gripper launch exited early ({process.returncode})")
            rclpy.spin_once(node, timeout_sec=0.1)
            scene_ready = scene.service_is_ready()
            action_ready = action.server_is_ready()
            if present:
                if (scene_ready and action_ready and last_joints[0] is not None
                        and time.monotonic() - last_joints[0] < 1.0):
                    return
            elif not scene_ready and not action_ready:
                return
        state = "ready" if present else "absent"
        raise TimeoutError(f"Real robot ROS stack did not become {state} within {timeout_sec:g}s")
    finally:
        node.destroy_subscription(subscription)
        node.destroy_client(scene)
        action.destroy()
        node.destroy_node()
        rclpy.shutdown()


def stop_process_group(process, timeout_sec, label):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"{label} did not confirm shutdown within {timeout_sec:g}s; "
                "robot state is UNKNOWN; inspect the robot before retrying") from error
    return process.returncode


def run_case_obstacle(log_file, stop, timeout_sec=45.0):
    """Apply the case in the new MoveIt instance; return only after it succeeds."""
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as stream:
        process = subprocess.Popen(
            ["ros2", "launch", PACKAGE, "case_obstacle.launch.py"],
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + timeout_sec
        while process.poll() is None:
            if stop():
                stop_process_group(process, 20.0, "case_obstacle")
                raise InterruptedError("Case registration interrupted")
            if time.monotonic() >= deadline:
                stop_process_group(process, 20.0, "case_obstacle")
                raise TimeoutError("Case registration timed out; see case_obstacle.log")
            time.sleep(0.1)
        if process.returncode != 0:
            raise RuntimeError(f"Case registration failed ({process.returncode}); see case_obstacle.log")


class RobotStack:
    def __init__(self, cycle_dir, stop, use_rviz=False, startup_timeout_sec=90.0,
                 shutdown_timeout_sec=40.0):
        self.cycle_dir = Path(cycle_dir)
        self.stop_requested = stop
        self.use_rviz = use_rviz
        self.startup_timeout_sec = startup_timeout_sec
        self.shutdown_timeout_sec = shutdown_timeout_sec
        self.process = None
        self.log_stream = None

    def start(self):
        wait_for_graph(False, 30.0, self.stop_requested)
        self.cycle_dir.mkdir(parents=True, exist_ok=True)
        self.log_stream = (self.cycle_dir / "demo_gripper.log").open("w")
        self.process = subprocess.Popen(
            ["ros2", "launch", PACKAGE, "demo_gripper.launch.py", "mode:=real",
             f"use_rviz:={'true' if self.use_rviz else 'false'}"],
            stdout=self.log_stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_graph(True, self.startup_timeout_sec, self.stop_requested, self.process)
            run_case_obstacle(self.cycle_dir / "case_obstacle.log", self.stop_requested)
        except BaseException:
            try:
                self.stop()
            except BaseException as error:
                raise RuntimeError(
                    f"robot state is UNKNOWN: startup cleanup failed: {error}") from error
            raise

    def stop(self):
        try:
            if self.process is not None:
                stop_process_group(self.process, self.shutdown_timeout_sec, "demo_gripper")
                wait_for_graph(False, 30.0, lambda: False)
        finally:
            if self.log_stream is not None:
                self.log_stream.close()
