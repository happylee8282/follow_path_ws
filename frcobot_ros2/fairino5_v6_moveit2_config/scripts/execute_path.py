#!/usr/bin/env python3
"""Validate and execute one complete, previously previewed FR5 TCP path."""
# Run as a node: join DDS before the ~1.1 s of imports below so that discovering MoveIt and the
# controller overlaps them. A new Fast DDS participant usually misses the peers' immediate replies
# and finds each one only at its next periodic announcement (up to 3 s).
if __name__ == "__main__":
    import os
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # Holds the context's participant until ExecutePath exists; ignores the launch's node remap.
    DISCOVERY_NODE = rclpy.create_node("execute_path_discovery", use_global_arguments=False,
                                       enable_rosout=False, start_parameter_services=False)
import copy
import csv
from datetime import datetime, timezone
import io
import math
import json
import os
from pathlib import Path
import select
import signal
import termios
import threading
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosidl_runtime_py.convert import message_to_ordereddict
from rclpy.signals import SignalHandlerOptions
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from controller_manager_msgs.srv import ListControllers
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (PlanningSceneComponents, Constraints, JointConstraint,
                             MoveItErrorCodes)
from moveit_msgs.srv import GetPlanningScene, GetPositionFK, GetStateValidity
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from fairino_msgs.msg import RobotNonrtState
from geometry_msgs.msg import Point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
from scipy.spatial.transform import Rotation, Slerp
import yaml

from capture_start import atomic_write
from path_error_report import analyze_run
from path_preview_data import load_path, extend_motion_path
from path_preview_orientation import DEFAULTS as ORIENTATION_DEFAULTS
from case_obstacle import case_geometry_sha256
from path_trajectory import (JOINTS, digest, strict_json, unpack_trajectory,
                             model_fingerprint, semantic_fingerprint, interpolation_samples,
                             fine_alignment_trajectory)
from path_nozzle_metrics import enter_to_csv_end_metrics, preview_tcp_path_to_time
from joint_corridor import (CORRIDOR_KEYS, constraint_specs, parse_joint_corridor,
                            require_positions, validate_against_robot_limits)
from label_path_config import FIELDS as LABEL_FIELDS, OPTIONAL_FIELDS as LABEL_OPTIONAL_FIELDS, validate_config
from init_set import missing_init_set_message, parse_init_set

DEFAULTS = {
    "preview_result": "src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/latest.json",
    "output_dir": "src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/execution_runs",
    "approach_scale": 0.03,
    "check_only": False, "wait_for_enter_at_path_start": True,
    "start_joint_tolerance_rad": 0.01, "start_position_tolerance_m": 0.002,
    "start_orientation_tolerance_rad": 0.02, "path_joint_tolerance_rad": 0.1,
    "fine_start_joint_tolerance_rad": 0.0002,
    "fine_start_position_tolerance_m": 0.0001,
    "fine_start_orientation_tolerance_rad": 0.001,
    "fine_start_max_correction_rad": 0.005,
    "fine_start_duration_sec": 3.0, "fine_start_settle_sec": 0.5,
    "goal_joint_tolerance_rad": 0.01, "goal_position_tolerance_m": 0.002,
    "goal_orientation_tolerance_rad": 0.02, "goal_time_tolerance_sec": 2.0,
    "timeout_margin_sec": 15.0, "state_max_age_sec": 0.5, "service_timeout_sec": 15.0,
    "cancel_timeout_sec": 5.0, "validation_step_sec": 0.05, "validation_joint_step_rad": 0.02,
    "dispense_enabled": True, "dispense_with_mock": False, "wait_for_enter_each_label": True,
    "dispense_on_dwell_sec": 0.0, "dispense_off_dwell_sec": 0.0,
    "dispense_confirm_timeout_sec": 1.0, "dispense_heartbeat_sec": 0.1,
    "use_init_set": True,
    # full: collision + FK tilt on every validation sample. minimal: joint limits and corridor on
    # every sample, collision + FK tilt only every minimal_service_interval_sec (preview already
    # checked them at 0.1 mm spacing).
    "validation_mode": "minimal", "minimal_service_interval_sec": 1.0,
    # Skip the spline re-check when this same bundle already passed it against an identical
    # Planning Scene, robot model and joint limits (validation_cache.json in the bundle folder).
    "reuse_validation": True,
    # Measured TCP / joint tracking samples during the path (50 Hz) for path_error_report.
    "tracking_sample_period_sec": 0.02,
    # Joint re-check after the controller reports arrival. The controller itself enforces
    # constraints.<joint>.goal; a fresh /joint_states sample can differ by sensor noise.
    "boundary_joint_tolerance_rad": 0.0004,
    "init_set_file": "src/frcobot_ros2/fairino5_v6_moveit2_config/config/init_set.yaml",
}
# Zero is a valid dwell; every other float setting must be positive.
NON_NEGATIVE = {"dispense_on_dwell_sec", "dispense_off_dwell_sec"}
# fairino_dispense turns the DO off 0.5 s after the last True command.
MAX_DISPENSE_HEARTBEAT_SEC = 0.2
MOCK_HARDWARE_PLUGIN = "mock_components/GenericSystem"
APPROACH_GOAL_TOLERANCE_RAD = 0.0002


def interpolation_arrays(trajectory, max_dt, max_joint_step, max_samples=20000):
    """path_trajectory.interpolation_samples as (t, q, velocity, acceleration) arrays: the same
    samples in the same order, one matrix product per segment instead of Python per sample.
    Kept here because path_trajectory.py is a preview input; editing it forces new previews."""
    times, positions, velocities, accelerations = [], [], [], []
    total = 0
    for left, right in zip(trajectory.points, trajectory.points[1:]):
        t0 = left.time_from_start.sec+left.time_from_start.nanosec/1e9
        t1 = right.time_from_start.sec+right.time_from_start.nanosec/1e9
        h = t1-t0
        q0, q1 = np.asarray(left.positions), np.asarray(right.positions)
        delta = q1-q0
        if left.accelerations:
            v0, v1 = np.asarray(left.velocities)*h, np.asarray(right.velocities)*h
            a0, a1 = np.asarray(left.accelerations)*h*h, np.asarray(right.accelerations)*h*h
            d = delta-v0-a0/2; v = v1-v0-a0; a = a1-a0
            c = np.array([q0, v0, a0/2, 10*d-4*v+a/2, -15*d+7*v-a, 6*d-3*v+a/2])
        elif left.velocities:
            v0, v1 = np.asarray(left.velocities)*h, np.asarray(right.velocities)*h
            c = np.array([q0, v0, 3*delta-2*v0-v1, -2*delta+v0+v1])
        else:
            c = np.array([q0, delta])
        count = max(2, math.ceil(h/max_dt), math.ceil(float(np.max(np.abs(delta)))/max_joint_step))
        total += count+1
        if total > max_samples:
            raise ValueError("Trajectory requires too many validation samples")
        u = np.linspace(0, 1, count+1)
        k = np.arange(len(c))
        powers = u[:, None]**k
        times.append(t0+u*h)
        positions.append(powers@c)
        velocities.append((powers[:, :-1]*k[1:])@c[1:]/h)
        accelerations.append((powers[:, :-2]*(k[2:]*(k[2:]-1)))@c[2:]/(h*h) if len(c) > 2
                             else np.zeros((len(u), len(q0))))
    if not times:
        width = len(trajectory.joint_names)
        return np.empty(0), np.empty((0, width)), np.empty((0, width)), np.empty((0, width))
    return (np.concatenate(times), np.concatenate(positions), np.concatenate(velocities),
            np.concatenate(accelerations))


def corridor_violations(corridor, names, positions, tolerance=1e-9):
    """Row mask of joint_corridor.require_positions failures (it still words the error)."""
    bad = np.zeros(len(positions), dtype=bool)
    if not corridor["enabled"]:
        return bad
    if set(corridor["bounds_rad"]) - set(names):
        return ~bad
    for name, (low, high) in corridor["bounds_rad"].items():
        column = positions[:, list(names).index(name)]
        bad |= ~np.isfinite(column) | (column < low - tolerance) | (column > high + tolerance)
    return bad


class BackgroundWriter:
    """Write report files on a worker thread (atomic_write, fsync included).

    2026-11-01: on the Jetson's root eMMC a write or fsync can block for seconds while the
    kernel flushes other data. Doing that in the node thread stopped /joint_states handling
    and the dispenser heartbeat mid-motion ("Joint feedback became stale", dispenser OFF).
    While one write is in progress only the newest text per file is kept."""

    def __init__(self):
        self.pending = {}
        self.busy = False
        self.error = None
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self.run, name="report_writer", daemon=True)
        self.thread.start()

    def submit(self, path, text):
        with self.condition:
            self.pending[Path(path)] = text
            self.condition.notify_all()

    def run(self):
        while True:
            with self.condition:
                while not self.pending:
                    self.condition.wait()
                items, self.pending, self.busy = list(self.pending.items()), {}, True
            for path, text in items:
                try:
                    atomic_write(path, text)
                except Exception as error:  # reported by the final synchronous save
                    self.error = f"{path}: {error}"
            with self.condition:
                self.busy = False
                self.condition.notify_all()

    def flush(self, timeout=None):
        """Wait until every submitted file is written; False if timeout (s) ran out first."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.condition:
            while self.pending or self.busy:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self.condition.wait(remaining)
        return True


class ExecutePath(Node):
    def __init__(self):
        super().__init__("execute_path")
        for name, value in DEFAULTS.items():
            self.declare_parameter(name, value)
        self.stop_requested = False
        self.state = None
        self.received_at = 0.0
        self.service_clients = {}
        self.goal_response = self.action_handle = self.goal_result = None
        self.active_action = None
        self.files = {}
        # Path CSV and label YAML: once a motion goal was sent, a change only warns.
        self.editable_after_motion = set()
        self.data = None
        self.corridor = None
        self.path_markers = None
        self.tcp_trace = []
        self.reference_tcp_rows = []
        self.reference_path = np.empty((0, 3))
        self.process_reference_path = np.empty((0, 3))
        self.controller_tcp = None
        self.controller_tcp_received = 0.0
        self.latest_path_feedback = None
        self.confirmation_input = None
        self.path_tracking_active = False
        self.path_tracking_start = None
        self.tracking_samples = []
        self.last_execution_progress_log = 0.0
        self.segment_time_offset = 0.0
        self.dispense_windows = []
        self.mock_hardware = False
        self.dispense_do = False
        self.dispense_active = False
        self.dispense_expect_on = False
        self.dispense_state = None
        self.dispense_set_client = None
        self.init_set = None
        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        marker_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(
            MarkerArray, "/fr5/path_preview/markers", marker_qos)
        self.create_timer(0.1, self.publish_execution_markers)
        self.create_timer(self.value("tracking_sample_period_sec"), self.record_tracking_sample)
        self.report = {"schema_version": 1, "status": "VALIDATING", "goal_sent": False,
                       "approach_goal_sent": False, "path_goal_sent": False,
                       "check_only": self.value("check_only")}
        self.run_dir = Path(self.value("output_dir")).expanduser().absolute() / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex[:6])
        self.report_writer = BackgroundWriter()
        self.create_subscription(JointState, "/joint_states", self.on_state, qos_profile_sensor_data)
        self.create_subscription(RobotNonrtState, "/nonrt_state_data", self.on_controller_state, 10)
        self.move_action = ActionClient(self, MoveGroup, "/move_action")
        # fairino_dispense interface: Bool heartbeat, SetBool switch, latched Bool state.
        self.dispense_cmd_pub = self.create_publisher(Bool, "/dispense/cmd", 10)
        self.create_subscription(Bool, "/dispense/state", self.on_dispense_state, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        heartbeat = self.value("dispense_heartbeat_sec")
        if not 0 < heartbeat <= MAX_DISPENSE_HEARTBEAT_SEC:
            raise ValueError(f"dispense_heartbeat_sec must be in (0, {MAX_DISPENSE_HEARTBEAT_SEC}]")
        self.create_timer(heartbeat, self.dispense_heartbeat)
        self.action = ActionClient(self, FollowJointTrajectory,
                                   "/fairino5_controller/follow_joint_trajectory")

    def value(self, name):
        return self.get_parameter(name).value

    def save(self, sync=False):
        """Hand result.json/latest.json to the background writer so a slow disk never holds the
        node thread; sync=True (the final save) waits for earlier writes and writes in place."""
        self.report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        writer = getattr(self, "report_writer", None)
        if sync and writer is not None:
            writer.flush()
            if writer.error:
                self.report["report_write_error"] = writer.error
        files = {
            self.run_dir / "result.json": json.dumps(self.report, indent=2, allow_nan=False)+"\n",
            self.run_dir.parent / "latest.json": json.dumps({
                "status": self.report["status"], "result_file": str(self.run_dir / "result.json")})+"\n"}
        for path, text in files.items():
            if sync or writer is None:
                atomic_write(path, text)
            else:
                writer.submit(path, text)

    def check_stop(self):
        if self.stop_requested or not rclpy.ok():
            raise InterruptedError("Execution interrupted")

    def open_confirmation_terminal(self):
        """Open the controlling terminal directly; ros2 launch gives child stdin a pipe."""
        if not (self.value("wait_for_enter_at_path_start") or self.value("wait_for_enter_each_label")):
            return
        try:
            self.confirmation_input = open("/dev/tty", "r", buffering=1)
        except OSError as error:
            raise RuntimeError(
                "Cannot read Enter from /dev/tty; launch execute_path from an interactive terminal "
                "or set wait_for_enter_at_path_start:=false wait_for_enter_each_label:=false") from error

    def discard_pending_input(self):
        """Drop keys typed before the prompt so an early Enter cannot start the next motion."""
        try:
            termios.tcflush(self.confirmation_input.fileno(), termios.TCIFLUSH)
        except (OSError, termios.error, ValueError):
            pass

    def wait_for_path_confirmation(self):
        if self.confirmation_input is None:
            raise RuntimeError("Interactive terminal was not opened before approach")
        self.discard_pending_input()
        self.report.update(status="WAITING_FOR_CONFIRMATION", confirmation_required=True)
        self.save()
        self.get_logger().warn(
            "Robot is at the Reference path start and holding. Press Enter in this terminal to begin; Ctrl+C to abort.")
        while True:
            self.check_stop()
            readable, _, _ = select.select([self.confirmation_input], [], [], 0.05)
            rclpy.spin_once(self, timeout_sec=0.0)
            if readable:
                if self.confirmation_input.readline() == "":
                    raise RuntimeError("Terminal input closed before Enter; path was not started")
                self.report["enter_pressed_at_utc"] = datetime.now(timezone.utc).isoformat()
                try:
                    transform = self.tf_buffer.lookup_transform(
                        "base_link", "fr5_tool_tcp", rclpy.time.Time())
                    now = self.get_clock().now().nanoseconds / 1e9
                    stamp = transform.header.stamp.sec + transform.header.stamp.nanosec / 1e9
                    if 0 <= now - stamp <= self.value("state_max_age_sec"):
                        xyz = np.array([transform.transform.translation.x,
                                        transform.transform.translation.y,
                                        transform.transform.translation.z])
                        if len(self.process_reference_path) >= 2:
                            self.report["enter_tcp_to_csv_distance_mm"] = (
                                self.polyline_distance(xyz, self.process_reference_path) * 1000.0)
                            self.report["enter_tcp_tf_stamp_sec"] = stamp
                except TransformException:
                    pass
                break
        self.wait_state()
        self.recheck_files()
        if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
            raise RuntimeError("Planning scene changed while waiting at the path start; rerun validation")
        self.verify_current(0, "start")
        self.recheck_start_after_wait()
        self.report.update(confirmation_required=False,
                           confirmation_received_at_utc=datetime.now(timezone.utc).isoformat())
        self.save()

    def wait(self, future, timeout=None, cleanup=False):
        deadline = time.monotonic() + (self.value("service_timeout_sec") if timeout is None else timeout)
        while not future.done() and time.monotonic() < deadline:
            if not cleanup:
                self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.02)
        if not future.done() or future.result() is None:
            raise TimeoutError("ROS response timed out")
        return future.result()

    def service_client(self, kind, name):
        """Cached client, ready to call. Readiness is polled every 20 ms: rclpy's wait_for_service
        sleeps in 0.25 s steps."""
        self.check_stop()
        if name not in self.service_clients:
            client = self.create_client(kind, name)
            deadline = time.monotonic() + self.value("service_timeout_sec")
            while not client.service_is_ready():
                self.check_stop()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Service unavailable: {name}")
                time.sleep(0.02)
            self.service_clients[name] = client
        return self.service_clients[name]

    def service(self, kind, name, request):
        return self.wait(self.service_client(kind, name).call_async(request))

    def parameters(self, node, names):
        reply = self.service(GetParameters, f"/{node}/get_parameters", GetParameters.Request(names=names))
        if len(reply.values) != len(names):
            raise ValueError(f"Missing parameters on {node}")
        return dict(zip(names, reply.values))

    def on_state(self, message):
        if len(message.name) != len(message.position) or len(set(message.name)) != len(message.name):
            return
        values = dict(zip(message.name, message.position))
        if all(j in values and math.isfinite(values[j]) for j in JOINTS):
            self.state, self.received_at = message, time.monotonic()

    def on_controller_state(self, message):
        values = [message.cart_x_cur_pos, message.cart_y_cur_pos, message.cart_z_cur_pos,
                  message.cart_a_cur_pos, message.cart_b_cur_pos, message.cart_c_cur_pos]
        if all(math.isfinite(value) for value in values):
            self.controller_tcp = {
                "xyz_m": [value / 1000.0 for value in values[:3]],
                "rpy_deg": values[3:], "controller_timestamp": int(message.timestamp)}
            self.controller_tcp_received = time.monotonic()

    def on_path_feedback(self, message):
        self.latest_path_feedback = (message.feedback, time.monotonic())
        if not self.path_tracking_active:
            return
        stamp = message.feedback.desired.time_from_start
        elapsed = self.segment_time_offset + stamp.sec + stamp.nanosec / 1e9
        now = time.monotonic()
        if now - self.last_execution_progress_log >= 1.0:
            self.last_execution_progress_log = now
            progress = self.execution_progress(elapsed)
            if progress is not None:
                self.report["last_execution_progress"] = progress
                self.get_logger().info(
                    f"EXEC label {progress['label']} ({progress['label_index']}/"
                    f"{progress['label_count']}) | phase={progress['phase']} | "
                    f"label {progress['label_progress_percent']:.1f}% "
                    f"({progress['label_remaining_sec']:.1f}s remaining) | total "
                    f"{progress['total_progress_percent']:.1f}% "
                    f"({progress['total_remaining_sec']:.1f}s remaining) | "
                    f"target TCP {progress['target_tcp_speed_mm_s']:.3f} mm/s")

    def execution_progress(self, elapsed):
        """Return the active label, phase, and YAML-derived TCP target speed."""
        profile = self.preview.get("speed_profile", {})
        ranges = profile.get("label_sample_ranges")
        if not isinstance(ranges, list) or not ranges or self.duration <= 0:
            return None
        elapsed = min(self.duration, max(0.0, float(elapsed)))
        range_index = next((index for index, item in enumerate(ranges)
                            if elapsed <= float(item["end_time_sec"]) + 1e-9),
                           len(ranges) - 1)
        item = ranges[range_index]
        start, end = float(item["start_time_sec"]), float(item["end_time_sec"])
        duration = max(1e-9, end - start)
        label_progress = min(1.0, max(0.0, (elapsed - start) / duration))
        label = int(item["id"])
        phase = "path"
        if self.data is not None and "point_metadata" in self.data:
            reference_xyz, _ = self.reference_tcp_at(elapsed)
            positions = np.asarray(self.data["positions"], dtype=float)
            nearest = int(np.argmin(np.sum((positions-reference_xyz) ** 2, axis=1)))
            phase = self.data["point_metadata"][nearest]["type"]
        config = self.label_configs.get(label)
        if config is not None:
            if phase in ("approach", "start"):
                speed = config["approach_speed_m_s"]
            elif phase == "retract":
                speed = config["retreat_speed_m_s"]
            else:
                speed = config["work_speed_m_s"]
            target_speed_mm_s = float(speed * 1000.0)
        else:
            target_speed_mm_s = float(profile.get("target_tcp_speed_mm_s", 0.0))
        return {
            "label": label, "label_index": range_index + 1, "label_count": len(ranges),
            "phase": phase, "target_tcp_speed_mm_s": target_speed_mm_s,
            "trajectory_time_sec": elapsed,
            "label_progress_percent": label_progress * 100.0,
            "label_remaining_sec": max(0.0, end - elapsed),
            "total_progress_percent": elapsed / self.duration * 100.0,
            "total_remaining_sec": max(0.0, self.duration - elapsed),
        }

    def fresh(self):
        if self.state is None:
            return False
        stamp = self.state.header.stamp
        age = (self.get_clock().now().nanoseconds-stamp.sec*10**9-stamp.nanosec)/1e9
        maximum = self.value("state_max_age_sec")
        return 0 <= age <= maximum and time.monotonic()-self.received_at <= maximum

    def catch_up_state(self, grace_sec=0.25):
        """After this thread was held up, queued callbacks run one per spin_once (timers may come
        first); let a waiting /joint_states through before calling feedback stale."""
        deadline = time.monotonic() + grace_sec
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.01)
            if self.fresh():
                return True
        return False

    def wait_state(self, after_ns=0):
        deadline = time.monotonic()+self.value("service_timeout_sec")
        while time.monotonic() < deadline:
            self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.fresh() and self.state.header.stamp.sec*10**9+self.state.header.stamp.nanosec > after_ns:
                return
        raise RuntimeError("Fresh six-joint feedback is unavailable")

    def checked_file(self, path, expected=None):
        path = Path(path).expanduser().absolute()
        raw = path.read_bytes()
        checksum = digest(raw)
        if expected is not None and checksum != expected:
            raise ValueError(f"Preview input changed: {path}; regenerate preview")
        self.files[path] = checksum
        return raw

    def recheck_files(self):
        """Inputs must stay as validated; after the first motion goal, a path CSV or label YAML
        edit (e.g. tuning the next run) only warns: the loaded trajectory is already in memory."""
        for path, checksum in self.files.items():
            try:
                changed = digest(path.read_bytes()) != checksum
            except OSError:
                changed = True
            if not changed:
                continue
            if self.report.get("goal_sent") and path in self.editable_after_motion:
                noted = self.report.setdefault("inputs_changed_during_motion", [])
                if str(path) not in noted:
                    noted.append(str(path))
                    self.get_logger().warn(
                        f"{path} changed after motion started; continuing with the loaded trajectory "
                        f"(the next run plans with the new file)")
                continue
            raise ValueError(f"Input changed during validation: {path}")

    def load_bundle(self):
        for key in DEFAULTS:
            if isinstance(DEFAULTS[key], float):
                value = self.value(key)
                if not math.isfinite(value) or value < 0 or (value == 0 and key not in NON_NEGATIVE):
                    raise ValueError(f"{key} must be {'non-negative' if key in NON_NEGATIVE else 'positive'} and finite")
        if self.value("approach_scale") > 1.0:
            raise ValueError("approach_scale must be in (0, 1]")
        if not isinstance(self.value("reuse_validation"), bool):
            raise ValueError("reuse_validation must be true or false")
        if self.value("validation_mode") not in ("full", "minimal"):
            raise ValueError("validation_mode must be full or minimal")
        path = Path(self.value("preview_result")).expanduser().absolute()
        document = strict_json(path.read_bytes())
        if "result_file" in document:
            path = Path(document["result_file"])
            if not path.is_absolute():
                raise ValueError("latest.json must reference an absolute result_file")
        report = strict_json(self.checked_file(path))
        if (report.get("schema_version") != 1 or report.get("status") != "PLANNED"
                or report.get("cartesian_error_code") != 1
                or not 1.0-1e-6 <= report.get("cartesian_fraction", -1) <= 1.0+1e-6
                or report.get("reference_frame") != "base_link" or report.get("tcp_frame") != "fr5_tool_tcp"):
            raise ValueError("A complete PLANNED preview for base_link -> fr5_tool_tcp is required")
        if report.get("execution_trajectory_file") != "execution_trajectory.json":
            raise ValueError("This preview has no execution bundle; restart preview_path.launch.py")
        for filename, checksum in (("csv_file", "csv_sha256"), ("start_pose_file", "start_pose_sha256"),
                                   ("settings_file", "settings_file_sha256")):
            if report.get(filename):
                self.checked_file(report[filename], report[checksum])
                if filename == "csv_file":
                    self.editable_after_motion.add(Path(report[filename]).expanduser().absolute())
        raw = self.checked_file(path.parent / "execution_trajectory.json", report["execution_trajectory_sha256"])
        self.trajectory = unpack_trajectory(strict_json(raw))
        required_reference_files = (
            ("reference_joint_file", "reference_joint_sha256"),
            ("reference_tcp_file", "reference_tcp_sha256"),
            ("reference_path_file", "reference_path_sha256"),
        )
        reference_payloads = {}
        for filename_key, checksum_key in required_reference_files:
            filename = report.get(filename_key)
            checksum = report.get(checksum_key)
            if not filename or not checksum:
                raise ValueError("Selected result has no saved joint/TCP/path Reference bundle; rerun preview")
            reference_payloads[filename_key] = self.checked_file(path.parent / filename, checksum)
        self.reference_tcp_rows = list(csv.DictReader(io.StringIO(
            reference_payloads["reference_tcp_file"].decode("utf-8"))))
        if len(self.reference_tcp_rows) != len(self.trajectory.points):
            raise ValueError("TCP Reference samples do not match the planned joint trajectory")
        path_rows = csv.DictReader(io.StringIO(reference_payloads["reference_path_file"].decode("utf-8")))
        self.reference_path = np.asarray([[float(row["base_x_m"]), float(row["base_y_m"]),
                                           float(row["base_z_m"])] for row in path_rows], dtype=float)
        if len(self.reference_path) < 2 or not np.all(np.isfinite(self.reference_path)):
            raise ValueError("Saved geometric Reference path is invalid")
        self.reference_dir = str(path.parent)
        settings = yaml.safe_load(self.checked_file(path.parent / "effective_parameters.yaml",
                    report["effective_parameters_sha256"]))["preview_path"]["ros__parameters"]
        if settings != report["effective_parameters"]:
            raise ValueError("Preview effective parameters disagree with its report")
        missing_orientation = set(ORIENTATION_DEFAULTS) - set(settings)
        if missing_orientation:
            raise ValueError(
                f"Preview Reference lacks current orientation settings {sorted(missing_orientation)}; "
                "rerun preview_path.launch.py")
        missing_corridor = set(CORRIDOR_KEYS) - set(settings)
        if missing_corridor:
            raise ValueError(
                f"Preview Reference lacks joint corridor settings {sorted(missing_corridor)}; "
                "rerun preview_path.launch.py")
        self.corridor = parse_joint_corridor(settings)
        profile = report.get("speed_profile")
        label_configs, selected_labels = {}, report.get("selected_labels")
        if profile and profile.get("mode") == "per_label":
            records = report.get("label_config_files")
            if (not isinstance(records, list) or not isinstance(selected_labels, list)
                    or [record.get("id") for record in records] != selected_labels
                    or profile.get("tcp_acceleration_mm_s2") != settings["tcp_acceleration_mm_s2"]
                    or profile.get("planned_tcp_speed_tolerance_mm_s") !=
                       settings["planned_tcp_speed_tolerance_mm_s"]
                    or not 0 < profile.get("duration_sec", -1)):
                raise ValueError("Reference lacks valid per-label settings; rerun preview_path.launch.py")
            for record in records:
                if not record.get("file") or not record.get("sha256"):
                    raise ValueError(
                        "Multi-label check used in-memory defaults; create/tune each single-label "
                        "YAML and rerun preview before execution")
                self.checked_file(record["file"], record["sha256"])
                self.editable_after_motion.add(Path(record["file"]).expanduser().absolute())
                config = validate_config({**{key: record[key] for key in LABEL_FIELDS},
                                          **{key: record.get(key) for key in LABEL_OPTIONAL_FIELDS}},
                                         record["id"], record["file"])
                label_configs[record["id"]] = config
            expected_profiles = [{"id": label,
                "work_speed_mm_s": label_configs[label]["work_speed_m_s"] * 1000.0,
                "approach_speed_mm_s": label_configs[label]["approach_speed_m_s"] * 1000.0,
                "retreat_speed_mm_s": label_configs[label]["retreat_speed_m_s"] * 1000.0}
                for label in selected_labels]
            if profile.get("label_profiles") != expected_profiles:
                raise ValueError("Reference speed profile disagrees with label YAML files")
        else:
            speed_keys = ("target_tcp_speed_mm_s", "tcp_acceleration_mm_s2",
                          "planned_tcp_speed_tolerance_mm_s")
            if (not isinstance(profile, dict)
                    or any(key not in settings or profile.get(key) != settings[key]
                           for key in speed_keys)
                    or not 0 <= profile.get("cruise_start_time_sec", -1) <
                           profile.get("cruise_end_time_sec", -1) <= profile.get("duration_sec", -1)):
                raise ValueError("Reference lacks a valid TCP speed profile; rerun preview_path.launch.py")
        self.settings, self.preview = settings, report
        self.label_configs = label_configs
        self.data = load_path(report["csv_file"], report["start_pose_file"],
                              settings["csv_x_axis"], settings["csv_z_axis"],
                              {key: settings[key] for key in ORIENTATION_DEFAULTS},
                              settings.get("csv_coordinate_mode", "anchor_first"),
                              selected_labels if label_configs else None,
                              label_configs if label_configs else None,
                              settings.get("csv_to_base_yaw_deg", 0.0),
                              report.get("tcp_z_reference_mm"))
        if (self.reference_path.shape != (len(self.data["positions"]), 3)
                or not np.allclose(self.reference_path, self.data["positions"], atol=1e-9)):
            raise ValueError("Saved Reference path differs from the selected label geometry")
        if settings.get("use_lead_segments", False):
            self.data = extend_motion_path(
                self.data, settings["target_tcp_speed_mm_s"],
                settings["tcp_acceleration_mm_s2"], settings["lead_distance_factor"])
            filename = report.get("reference_process_path_file")
            checksum = report.get("reference_process_path_sha256")
            if not filename or not checksum:
                raise ValueError("Reference lacks its CSV-only process path")
            process_rows = csv.DictReader(io.StringIO(self.checked_file(
                path.parent / filename, checksum).decode("utf-8")))
            self.process_reference_path = np.asarray([[float(row[f"base_{axis}_m"])
                for axis in "xyz"] for row in process_rows], dtype=float)
            if (self.process_reference_path.shape !=
                    (len(self.data["process_positions"]), 3)
                    or not np.allclose(self.process_reference_path,
                                        self.data["process_positions"], atol=1e-9)):
                raise ValueError("Saved process path differs from the current CSV geometry")
            if (not 0 <= profile.get("process_start_time_sec", -1) <
                    profile.get("process_end_time_sec", -1) <= profile["duration_sec"]
                    or profile.get("process_duration_sec", float("inf")) >
                    settings["max_process_duration_sec"] + 1e-6):
                raise ValueError("Reference lacks a valid under-limit process speed interval")
        last = self.trajectory.points[-1].time_from_start
        self.duration = last.sec+last.nanosec/1e9
        if abs(self.duration - profile["duration_sec"]) > 1e-6:
            raise ValueError("Reference TCP speed profile duration differs from its trajectory")
        # Label stops (segments, per-label Enter) apply whether or not the DO is driven;
        # dispense_enabled only decides the dispenser output (check_dispenser).
        if label_configs:
            self.dispense_windows = self.checked_dispense_windows(profile, selected_labels)
        if self.value("use_init_set"):
            self.init_set = self.load_init_set()
        self.report.update(preview_result=str(path), reference_dir=self.reference_dir,
                           trajectory_sha256=digest(raw), trajectory_points=len(self.trajectory.points), duration_sec=self.duration,
                           path_start_joint_positions={j:self.trajectory.points[0].positions[self.trajectory.joint_names.index(j)] for j in JOINTS},
                           joint_corridor=self.corridor, dispense_windows=self.dispense_windows,
                           init_set=self.init_set,
                           parameters={key:self.value(key) for key in DEFAULTS})
        self.save()

    @staticmethod
    def marker_point(position):
        return Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))

    def publish_execution_markers(self):
        """Show the selected CSV path and live TCP position in RViz."""
        if self.data is None:
            return
        now = self.get_clock().now().to_msg()
        markers = []

        def add(kind, marker_id, color, scale):
            marker = Marker()
            marker.header.frame_id = "base_link"
            marker.header.stamp = now
            marker.ns, marker.id = "fr5_path_execution", marker_id
            marker.type, marker.action = kind, Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x, marker.scale.y, marker.scale.z = scale
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = (*color, 1.0)
            markers.append(marker)
            return marker

        def label(marker_id, position, value, color):
            marker = add(Marker.TEXT_VIEW_FACING, marker_id, color, (0.0, 0.0, 0.014))
            marker.pose.position = self.marker_point([position[0], position[1], position[2] + 0.018])
            marker.text = value

        # The path, start/end and process markers stay fixed for a loaded path: build them once
        # (about 9 ms for a 1655-point path) and only restamp them.
        if self.path_markers is None or self.path_markers[0] is not self.data:
            positions = np.asarray(self.data["positions"], dtype=float)
            line = add(Marker.LINE_STRIP, 0, (0.1, 0.9, 0.2), (0.002, 0.0, 0.0))
            line.points = [self.marker_point(point) for point in positions]
            for marker_id, index, title, color in (
                    (1, 0, "START", (0.1, 1.0, 0.1)),
                    (2, len(positions)-1, "END", (1.0, 0.2, 0.2))):
                point = positions[index]
                dot = add(Marker.SPHERE, marker_id, color, (0.008, 0.008, 0.008))
                dot.pose.position = self.marker_point(point)
                label(marker_id + 10, point, title, color)
            if "process_start_index" in self.data:
                for marker_id, index, title in (
                        (6, self.data["process_start_index"], "CSV PROCESS START"),
                        (7, self.data["process_end_index"], "CSV PROCESS END")):
                    point = positions[index]
                    dot = add(Marker.SPHERE, marker_id, (1.0, 0.85, 0.0), (0.008, 0.008, 0.008))
                    dot.pose.position = self.marker_point(point)
                    label(marker_id + 10, point, title, (1.0, 0.85, 0.0))
            self.path_markers = (self.data, positions, markers)
        _, positions, fixed_markers = self.path_markers
        for marker in fixed_markers:
            marker.header.stamp = now
        markers = list(fixed_markers)

        try:
            transform = self.tf_buffer.lookup_transform("base_link", "fr5_tool_tcp", rclpy.time.Time())
            current = np.array([transform.transform.translation.x,
                                transform.transform.translation.y,
                                transform.transform.translation.z], dtype=float)
            if np.all(np.isfinite(current)):
                self.tcp_trace.append(current.tolist())
                self.tcp_trace = self.tcp_trace[-3000:]
                distances = np.linalg.norm(positions-current, axis=1)
                nearest = int(np.argmin(distances))
                target = positions[nearest]
                actual = add(Marker.SPHERE, 3, (1.0, 0.85, 0.0), (0.012, 0.012, 0.012))
                actual.pose.position = self.marker_point(current)
                trail = add(Marker.LINE_STRIP, 4, (0.0, 0.85, 1.0), (0.003, 0.0, 0.0))
                trail.points = [self.marker_point(point) for point in self.tcp_trace]
                closest = add(Marker.SPHERE, 5, (1.0, 0.1, 1.0), (0.009, 0.009, 0.009))
                closest.pose.position = self.marker_point(target)
                label(15, current,
                      f"TCP  |  CSV {nearest+1}/{len(positions)} ({100*nearest/max(1,len(positions)-1):.0f}%)"
                      f"  |  {distances[nearest]*1000:.1f} mm from path",
                      (1.0, 0.85, 0.0))
        except TransformException:
            pass

        middle = positions[len(positions)//2]
        label(16, middle, self.report.get("status", "EXECUTING"), (1.0, 1.0, 1.0))
        self.marker_pub.publish(MarkerArray(markers=markers))

    def reference_tcp_at(self, elapsed):
        times = np.asarray([float(row["time_from_start_sec"]) for row in self.reference_tcp_rows])
        if elapsed <= times[0]:
            first = self.reference_tcp_rows[0]
            return np.array([float(first[k]) for k in ("x_m", "y_m", "z_m")]), np.array(
                [float(first[k]) for k in ("qx", "qy", "qz", "qw")])
        if elapsed >= times[-1]:
            last = self.reference_tcp_rows[-1]
            return np.array([float(last[k]) for k in ("x_m", "y_m", "z_m")]), np.array(
                [float(last[k]) for k in ("qx", "qy", "qz", "qw")])
        right = int(np.searchsorted(times, elapsed, side="right"))
        left = right - 1
        span = times[right] - times[left]
        ratio = 0.0 if span <= 0 else (elapsed - times[left]) / span
        a, b = self.reference_tcp_rows[left], self.reference_tcp_rows[right]
        p0 = np.array([float(a[k]) for k in ("x_m", "y_m", "z_m")])
        p1 = np.array([float(b[k]) for k in ("x_m", "y_m", "z_m")])
        q0 = [float(a[k]) for k in ("qx", "qy", "qz", "qw")]
        q1 = [float(b[k]) for k in ("qx", "qy", "qz", "qw")]
        rotations = Rotation.from_quat([q0, q1])
        quat = Slerp([0.0, 1.0], rotations)([ratio]).as_quat()[0]
        return p0 + ratio * (p1-p0), quat

    def record_tracking_sample(self):
        if not self.path_tracking_active or self.latest_path_feedback is None:
            return
        feedback, feedback_received = self.latest_path_feedback
        names = list(feedback.joint_names)
        if (not feedback.desired.positions or not feedback.actual.positions
                or set(names) != set(self.trajectory.joint_names)):
            return
        desired = dict(zip(names, feedback.desired.positions))
        actual = dict(zip(names, feedback.actual.positions))
        if not all(math.isfinite(desired[j]) and math.isfinite(actual[j]) for j in self.trajectory.joint_names):
            return
        stamp = feedback.desired.time_from_start
        elapsed = self.segment_time_offset + stamp.sec + stamp.nanosec / 1e9
        reference_xyz, reference_quat = self.reference_tcp_at(elapsed)
        row = {"sample_index": len(self.tracking_samples), "sample_time_utc": datetime.now(timezone.utc).isoformat(),
               "trajectory_time_sec": elapsed, "feedback_age_sec": time.monotonic()-feedback_received}
        for joint in self.trajectory.joint_names:
            row[f"reference_{joint}_rad"] = float(desired[joint])
            row[f"actual_{joint}_rad"] = float(actual[joint])
            row[f"error_{joint}_rad"] = float(actual[joint]-desired[joint])
        for axis, value in zip("xyz", reference_xyz):
            row[f"reference_tcp_{axis}_m"] = float(value)
        for axis, value in zip(("qx", "qy", "qz", "qw"), reference_quat):
            row[f"reference_tcp_{axis}"] = float(value)
        if self.state is not None:
            joint_state = dict(zip(self.state.name, self.state.position))
            if all(j in joint_state for j in self.trajectory.joint_names):
                for joint in self.trajectory.joint_names:
                    row[f"joint_state_{joint}_rad"] = float(joint_state[joint])
        try:
            transform = self.tf_buffer.lookup_transform("base_link", "fr5_tool_tcp", rclpy.time.Time())
            tf_xyz = np.array([transform.transform.translation.x, transform.transform.translation.y,
                               transform.transform.translation.z], dtype=float)
            tf_quat = np.array([transform.transform.rotation.x, transform.transform.rotation.y,
                                transform.transform.rotation.z, transform.transform.rotation.w], dtype=float)
            if np.all(np.isfinite(tf_xyz)) and np.all(np.isfinite(tf_quat)):
                row["tf_stamp_sec"] = transform.header.stamp.sec + transform.header.stamp.nanosec / 1e9
                for axis, value in zip("xyz", tf_xyz):
                    row[f"tf_tcp_{axis}_m"] = float(value)
                for axis, value in zip(("qx", "qy", "qz", "qw"), tf_quat):
                    row[f"tf_tcp_{axis}"] = float(value)
                row["tf_tcp_error_mm"] = float(np.linalg.norm(tf_xyz-reference_xyz)*1000.0)
                dot = min(1.0, abs(float(np.dot(tf_quat, reference_quat))))
                row["tf_orientation_error_deg"] = math.degrees(2.0*math.acos(dot))
                row["cross_track_error_mm"] = self.polyline_distance(tf_xyz, self.reference_path)*1000.0
                profile = self.preview.get("speed_profile", {})
                if (len(self.process_reference_path) >= 2 and
                        profile.get("process_start_time_sec", float("inf")) <= elapsed <=
                        profile.get("process_end_time_sec", float("-inf"))):
                    row["process_cross_track_error_mm"] = self.polyline_distance(
                        tf_xyz, self.process_reference_path) * 1000.0
        except TransformException:
            pass
        controller_age = time.monotonic()-self.controller_tcp_received
        row["controller_tcp_age_sec"] = controller_age
        if self.controller_tcp is not None and controller_age <= 0.25:
            controller_xyz = np.asarray(self.controller_tcp["xyz_m"], dtype=float)
            controller_quat = Rotation.from_euler("xyz", self.controller_tcp["rpy_deg"], degrees=True).as_quat()
            for axis, value in zip("xyz", controller_xyz):
                row[f"controller_tcp_{axis}_m"] = float(value)
            for axis, value in zip(("qx", "qy", "qz", "qw"), controller_quat):
                row[f"controller_tcp_{axis}"] = float(value)
            row["controller_tcp_error_mm"] = float(np.linalg.norm(controller_xyz-reference_xyz)*1000.0)
            row["controller_timestamp"] = self.controller_tcp["controller_timestamp"]
            row["controller_cross_track_error_mm"] = self.polyline_distance(
                controller_xyz, self.reference_path)*1000.0
            dot = min(1.0, abs(float(np.dot(controller_quat, reference_quat))))
            row["controller_orientation_error_deg"] = math.degrees(2.0*math.acos(dot))
            if all(f"tf_tcp_{axis}_m" in row for axis in "xyz"):
                tf_xyz = np.array([row[f"tf_tcp_{axis}_m"] for axis in "xyz"])
                row["controller_vs_tf_error_mm"] = float(np.linalg.norm(controller_xyz-tf_xyz)*1000.0)
                tf_quat = np.array([row[f"tf_tcp_{axis}"] for axis in ("qx", "qy", "qz", "qw")])
                pose_dot = min(1.0, abs(float(np.dot(controller_quat, tf_quat))))
                row["controller_vs_tf_orientation_deg"] = math.degrees(2.0*math.acos(pose_dot))
        self.tracking_samples.append(row)

    @staticmethod
    def polyline_distance(point, line):
        starts, ends = line[:-1], line[1:]
        vectors = ends-starts
        lengths2 = np.einsum("ij,ij->i", vectors, vectors)
        ratios = np.divide(np.einsum("ij,ij->i", point-starts, vectors), lengths2,
                           out=np.zeros_like(lengths2), where=lengths2 > 1e-18)
        projections = starts + np.clip(ratios, 0.0, 1.0)[:, None]*vectors
        return float(np.min(np.linalg.norm(projections-point, axis=1)))

    @staticmethod
    def summarize(values, scale=1.0):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            return {"sample_count": 0, "mae": None, "rmse": None, "p95_abs": None, "max_abs": None}
        return {"sample_count": int(len(values)), "mae": float(np.mean(np.abs(values))*scale),
                "rmse": float(np.sqrt(np.mean(np.square(values)))*scale),
                "p95_abs": float(np.percentile(np.abs(values), 95)*scale),
                "max_abs": float(np.max(np.abs(values))*scale)}

    @staticmethod
    def add_tf_speed_samples(rows, speed_profile):
        target_speed = speed_profile.get("target_tcp_speed_mm_s")
        cruise_start = speed_profile.get("cruise_start_time_sec", float("inf"))
        cruise_end = speed_profile.get("cruise_end_time_sec", float("-inf"))
        cruise_start = max(cruise_start, speed_profile.get("process_start_time_sec", cruise_start))
        cruise_end = min(cruise_end, speed_profile.get("process_end_time_sec", cruise_end))
        # Use a 0.2 s TF window rather than differencing adjacent noisy samples.
        valid_tf = [(index, row) for index, row in enumerate(rows)
                    if "tf_stamp_sec" in row and all(f"tf_tcp_{axis}_m" in row for axis in "xyz")]
        previous = 0
        for current in range(1, len(valid_tf)):
            _, row = valid_tf[current]
            stamp = row["tf_stamp_sec"]
            while previous < current - 1 and valid_tf[previous + 1][1]["tf_stamp_sec"] <= stamp - 0.2:
                previous += 1
            old = valid_tf[previous][1]
            dt = stamp - old["tf_stamp_sec"]
            if not 0.19 <= dt <= 0.5:
                continue
            now_xyz = np.array([row[f"tf_tcp_{axis}_m"] for axis in "xyz"])
            old_xyz = np.array([old[f"tf_tcp_{axis}_m"] for axis in "xyz"])
            row["tf_tcp_speed_mm_s"] = float(np.linalg.norm(now_xyz - old_xyz) * 1000.0 / dt)
            if (target_speed is not None and cruise_start + 0.2 <= row["trajectory_time_sec"] <= cruise_end):
                row["tf_cruise_speed_error_mm_s"] = row["tf_tcp_speed_mm_s"] - target_speed

    def finalize_tracking(self):
        self.path_tracking_active = False
        if not self.tracking_samples:
            return
        speed_profile = self.preview.get("speed_profile", {}) if hasattr(self, "preview") else {}
        target_speed = speed_profile.get("target_tcp_speed_mm_s")
        self.add_tf_speed_samples(self.tracking_samples, speed_profile)
        fields = []
        for row in self.tracking_samples:
            for key in row:
                if key not in fields:
                    fields.append(key)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(self.tracking_samples)
        atomic_write(self.run_dir / "tracking_samples.csv", stream.getvalue())
        axes = {}
        for axis in "xyz":
            axes[axis] = self.summarize([
                row[f"tf_tcp_{axis}_m"]-row[f"reference_tcp_{axis}_m"]
                for row in self.tracking_samples if f"tf_tcp_{axis}_m" in row], 1000.0)
        joint_metrics = {}
        for joint in self.trajectory.joint_names:
            joint_metrics[joint] = self.summarize(
                [row[f"error_{joint}_rad"] for row in self.tracking_samples], 180.0/math.pi)
        tf_error = self.summarize([row["tf_tcp_error_mm"] for row in self.tracking_samples
                                   if "tf_tcp_error_mm" in row])
        controller_error = self.summarize([row["controller_tcp_error_mm"] for row in self.tracking_samples
                                           if "controller_tcp_error_mm" in row])
        orientation_error = self.summarize([row["tf_orientation_error_deg"] for row in self.tracking_samples
                                            if "tf_orientation_error_deg" in row])
        controller_orientation = self.summarize([row["controller_orientation_error_deg"] for row in self.tracking_samples
                                                 if "controller_orientation_error_deg" in row])
        cross_track = self.summarize([row["cross_track_error_mm"] for row in self.tracking_samples
                                      if "cross_track_error_mm" in row])
        controller_cross_track = self.summarize([row["controller_cross_track_error_mm"] for row in self.tracking_samples
                                                 if "controller_cross_track_error_mm" in row])
        controller_vs_tf = self.summarize([row["controller_vs_tf_error_mm"] for row in self.tracking_samples
                                           if "controller_vs_tf_error_mm" in row])
        controller_vs_tf_orientation = self.summarize([
            row["controller_vs_tf_orientation_deg"] for row in self.tracking_samples
            if "controller_vs_tf_orientation_deg" in row])
        controller_count = sum("controller_tcp_error_mm" in row for row in self.tracking_samples)
        cruise_speeds = [row["tf_tcp_speed_mm_s"] for row in self.tracking_samples
                         if "tf_cruise_speed_error_mm_s" in row]
        metrics = {"sample_count": len(self.tracking_samples),
                   "time_tracking_tf_position_error_mm": tf_error,
                   "time_tracking_tf_axis_error_mm": axes,
                   "time_tracking_tf_orientation_error_deg": orientation_error,
                   "time_tracking_controller_position_error_mm": controller_error,
                   "time_tracking_controller_orientation_error_deg": controller_orientation,
                   "joint_tracking_error_deg": joint_metrics,
                   "tf_cross_track_error_mm": cross_track,
                   "tf_process_cross_track_error_mm": self.summarize([
                       row["process_cross_track_error_mm"] for row in self.tracking_samples
                       if "process_cross_track_error_mm" in row]),
                   "controller_cross_track_error_mm": controller_cross_track,
                   "controller_vs_tf_position_difference_mm": controller_vs_tf,
                   "controller_vs_tf_orientation_difference_deg": controller_vs_tf_orientation,
                   "controller_tcp_samples": controller_count,
                   "target_tcp_speed_mm_s": target_speed,
                   "tf_cruise_speed_mm_s": {
                       "sample_count": len(cruise_speeds),
                       "min": float(min(cruise_speeds)) if cruise_speeds else None,
                       "median": float(np.median(cruise_speeds)) if cruise_speeds else None,
                       "p95": float(np.percentile(cruise_speeds, 95)) if cruise_speeds else None,
                       "max": float(max(cruise_speeds)) if cruise_speeds else None},
                   "tf_cruise_speed_error_mm_s": self.summarize([
                       row["tf_cruise_speed_error_mm_s"] for row in self.tracking_samples
                       if "tf_cruise_speed_error_mm_s" in row]),
                   "physical_tool_to_workpiece_error_mm": None,
                   "physical_process_error_note": "No external tool-to-workpiece measurement is connected; TF cannot certify 0.03 mm process error.",
                   "tcp_source_note": "TF is derived from /joint_states; controller TCP comes from /nonrt_state_data in mm and degrees.",
                   "csv_file": str(self.run_dir / "tracking_samples.csv")}
        if self.value("wait_for_enter_at_path_start") and len(self.process_reference_path) >= 2:
            try:
                enter_window = (
                    self.tracking_samples, self.reference_path, self.process_reference_path,
                    self.data["process_start_index"], self.data["process_end_index"],
                    self.report.get("enter_pressed_at_utc"),
                    self.report.get("enter_tcp_to_csv_distance_mm"))
                preview_tcp_path = preview_tcp_path_to_time(
                    self.reference_tcp_rows, self.preview["speed_profile"]["process_end_time_sec"])
                metrics["tf_enter_to_csv_end_preview_cross_track_error_mm"] = enter_to_csv_end_metrics(
                    *enter_window, reference="preview_tcp", preview_tcp_path=preview_tcp_path)
                metrics["tf_enter_to_csv_end_target_cross_track_error_mm"] = enter_to_csv_end_metrics(
                    *enter_window, reference="enter_to_csv_end")
                metrics["tf_assumed_nozzle_on_to_csv_end_error_mm"] = enter_to_csv_end_metrics(
                    *enter_window)
            except ValueError as error:
                metrics["tf_enter_to_csv_end_preview_cross_track_error_mm"] = {
                    "status": "UNAVAILABLE", "detail": str(error)}
                metrics["tf_enter_to_csv_end_target_cross_track_error_mm"] = {
                    "status": "UNAVAILABLE", "detail": str(error)}
                metrics["tf_assumed_nozzle_on_to_csv_end_error_mm"] = {
                    "status": "UNAVAILABLE", "detail": str(error)}
        atomic_write(self.run_dir / "tracking_metrics.json", json.dumps(metrics, indent=2, allow_nan=False)+"\n")
        self.report["tracking_metrics"] = metrics
        self.report["tracking_samples_file"] = str(self.run_dir / "tracking_samples.csv")
        self.report["tracking_metrics_file"] = str(self.run_dir / "tracking_metrics.json")
        if controller_count == 0:
            self.get_logger().warn("No fresh /nonrt_state_data TCP samples were captured; controller TCP metrics are empty")
        self.report_path_error()
        self.save()

    def report_path_error(self):
        """Actual TCP vs CSV dispensing path per label (path_error_summary.md in the run folder)."""
        if not self.dispense_windows or not self.report.get("segments"):
            return
        try:
            if getattr(self, "robot_xml", ""):
                atomic_write(self.run_dir / "robot_description.urdf", self.robot_xml)
            summary = analyze_run(self.run_dir, self.report)
        except Exception as error:  # the analysis must never fail an execution
            self.get_logger().warn(f"CSV path error report failed: {error}")
            return
        overall = summary["overall"]
        self.report["path_error_overall_mm"] = overall
        self.report["path_error_summary_file"] = str(self.run_dir / "path_error_summary.md")
        if overall["error"]["n"]:
            self.get_logger().info(
                f"Actual TCP vs CSV in strokes: mean {overall['error']['mean']:.3f}, "
                f"p95 {overall['error']['p95_abs']:.3f}, max {overall['error']['max_abs']:.3f} mm "
                f"(height p95 {overall['height']['p95_abs']:.3f}, lateral p95 "
                f"{overall['lateral']['p95_abs']:.3f}); per label: {self.run_dir / 'path_error_summary.md'}")

    def check_model(self):
        names = ["robot_description", "robot_description_semantic", "allow_trajectory_execution"]
        limit_keys = ("has_velocity_limits", "max_velocity", "has_acceleration_limits", "max_acceleration")
        names += [f"robot_description_planning.joint_limits.{j}.{k}" for j in JOINTS for k in limit_keys]
        values = self.parameters("move_group", names)
        xml, srdf = values["robot_description"].string_value, values["robot_description_semantic"].string_value
        self.robot_xml = xml
        self.mock_hardware = MOCK_HARDWARE_PLUGIN in xml
        if (model_fingerprint(xml) != self.preview["kinematic_model_sha256"]
                or semantic_fingerprint(srdf) != self.preview["semantic_model_sha256"]):
            raise ValueError("Robot kinematics/collision model changed; regenerate preview")
        if not self.value("check_only") and not values["allow_trajectory_execution"].bool_value:
            raise RuntimeError("Execution disabled in read_only mode; no motion goal sent")
        self.limits = {}
        joints = {j.get("name"): j for j in ET.fromstring(xml).findall("joint")}
        for j in JOINTS:
            limit = joints[j].find("limit")
            p = {key: values[f"robot_description_planning.joint_limits.{j}.{key}"] for key in limit_keys}
            if not p["has_velocity_limits"].bool_value or not p["has_acceleration_limits"].bool_value:
                raise ValueError(f"Explicit MoveIt velocity/acceleration limits required for {j}")
            row = [float(limit.get("lower")), float(limit.get("upper")),
                   min(float(limit.get("velocity")), p["max_velocity"].double_value), p["max_acceleration"].double_value]
            if not all(math.isfinite(v) for v in row) or row[0]>=row[1] or min(row[2:])<=0:
                raise ValueError(f"Invalid joint limits for {j}")
            self.limits[j] = row
        validate_against_robot_limits(self.corridor, self.limits)
        if self.init_set is not None:
            for j in JOINTS:
                low, high = self.limits[j][:2]
                if not low <= self.init_set[j] <= high:
                    raise ValueError(f"init_set {j}={self.init_set[j]:.6f} rad is outside URDF limits")

    def check_controller(self):
        permission = self.parameters("move_group", ["allow_trajectory_execution"])
        if not permission["allow_trajectory_execution"].bool_value:
            raise RuntimeError("Execution disabled in read_only mode; no motion goal sent")
        reply = self.service(ListControllers, "/controller_manager/list_controllers", ListControllers.Request())
        active = {c.name:c for c in reply.controller if c.state == "active"}
        if not {"fairino5_controller", "joint_state_broadcaster"}.issubset(active):
            raise RuntimeError("FR5 trajectory controller and joint state broadcaster must be active")
        if active["fairino5_controller"].type != "joint_trajectory_controller/JointTrajectoryController":
            raise RuntimeError("Unsupported trajectory controller")
        names = ["joints", "command_interfaces", "interpolation_method", "constraints.goal_time"]
        names += [f"constraints.{joint}.goal" for joint in JOINTS]
        p = self.parameters("fairino5_controller", names)
        if (set(p["joints"].string_array_value) != set(JOINTS)
                or list(p["command_interfaces"].string_array_value) != ["position"]
                or p["interpolation_method"].string_value != "splines"):
            raise RuntimeError("Controller must use j1..j6, position commands and splines interpolation")
        goal_tolerances = {joint: p[f"constraints.{joint}.goal"].double_value for joint in JOINTS}
        goal_time = p["constraints.goal_time"].double_value
        if (not math.isfinite(goal_time) or goal_time <= 0
                or any(not math.isfinite(value) or not 0 < value <= self.value("start_joint_tolerance_rad")
                       for value in goal_tolerances.values())):
            raise RuntimeError(
                "Controller approach goal tolerances are missing or too loose; "
                "restart demo_gripper.launch.py with the updated ros2_controllers.yaml")
        self.report["controller_approach_goal_tolerances_rad"] = goal_tolerances
        self.report["controller_goal_time_sec"] = goal_time
        self.save()

    def scene(self):
        return self.service(GetPlanningScene, "/get_planning_scene", GetPlanningScene.Request(
            components=PlanningSceneComponents(components=1023))).scene

    @staticmethod
    def scene_hash(scene):
        # Ignore timestamps refreshed by MoveIt; retain actual geometry/transforms and collision rules.
        items = {"world": scene.world, "acm": scene.allowed_collision_matrix,
                 "attached": scene.robot_state.attached_collision_objects,
                 "fixed_transforms": scene.fixed_frame_transforms,
                 "padding": scene.link_padding, "scale": scene.link_scale}
        def convert(value):
            if hasattr(value, "get_fields_and_field_types"):
                value = message_to_ordereddict(value)
            if isinstance(value, dict):
                return {k:convert(v) for k,v in value.items() if k != "stamp"}
            if isinstance(value, (list,tuple)):
                return [convert(v) for v in value]
            return value
        return digest(json.dumps(convert(items), sort_keys=True, allow_nan=False).encode())

    def robot_state(self, positions):
        state = copy.deepcopy(self.scene_start.robot_state)
        state.joint_state = JointState(name=list(self.trajectory.joint_names), position=list(positions))
        state.is_diff = False
        return state

    def fk(self, positions):
        return self.fk_pose(self.service(GetPositionFK, "/compute_fk",
                                         self.fk_request(self.robot_state(positions))))

    @staticmethod
    def fk_request(robot_state):
        request = GetPositionFK.Request(fk_link_names=["fr5_tool_tcp"], robot_state=robot_state)
        request.header.frame_id = "base_link"
        return request

    @staticmethod
    def fk_pose(result):
        if result.error_code.val != 1 or len(result.pose_stamped) != 1:
            raise RuntimeError("TCP FK verification failed")
        pose = result.pose_stamped[0].pose
        xyz = np.array([pose.position.x, pose.position.y, pose.position.z])
        q = np.array([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(q)) or abs(np.linalg.norm(q)-1)>1e-5:
            raise RuntimeError("Invalid TCP FK result")
        return xyz, q

    def verify_endpoint(self, positions, index, position_tolerance, angle_tolerance):
        xyz, q = self.fk(positions)
        distance = float(np.linalg.norm(xyz-self.data["positions"][index]))
        angle = 2*math.acos(min(1.0, abs(float(np.dot(q, self.data["orientations_xyzw"][index])))))
        if distance > position_tolerance or angle > angle_tolerance:
            raise ValueError(f"TCP differs from path endpoint: {distance:.6f} m, {angle:.6f} rad")
        return {"position_error_m": distance, "orientation_error_rad": angle}

    def verify_current(self, index, label):
        if not self.fresh():
            raise RuntimeError("Joint feedback became stale")
        values = dict(zip(self.state.name, self.state.position))
        positions = [values[j] for j in self.trajectory.joint_names]
        error = max(abs(a-b) for a,b in zip(positions, self.trajectory.points[index].positions))
        tolerance = (self.value("boundary_joint_tolerance_rad") if label == "goal"
                     else self.value(f"{label}_joint_tolerance_rad"))
        if error > tolerance:
            raise ValueError(f"Current joints differ from the verified {label} target by {error:.6f} rad")
        self.report[f"{label}_verification"] = {"joint_error_rad":error, **self.verify_endpoint(
            positions, index, self.value(f"{label}_position_tolerance_m"), self.value(f"{label}_orientation_tolerance_rad"))}

    def precise_start_errors(self):
        if not self.fresh():
            raise RuntimeError("Joint feedback became stale at the path start")
        values = dict(zip(self.state.name, self.state.position))
        positions = [values[j] for j in self.trajectory.joint_names]
        target = self.trajectory.points[0].positions
        joint_error = max(abs(a-b) for a, b in zip(positions, target))
        xyz, quat = self.fk(positions)
        expected_xyz = np.asarray(self.data["positions"][0])
        expected_quat = np.asarray(self.data["orientations_xyzw"][0])
        return {"joint_error_rad": joint_error,
                "position_error_m": float(np.linalg.norm(xyz - expected_xyz)),
                "orientation_error_rad": 2 * math.acos(min(1.0, abs(float(np.dot(quat, expected_quat)))))}

    def verify_precise_start(self, after_ns=0):
        errors = self.precise_start_errors()
        self.report["precise_start_last_errors"] = errors
        for key, setting in (("joint_error_rad", "fine_start_joint_tolerance_rad"),
                             ("position_error_m", "fine_start_position_tolerance_m"),
                             ("orientation_error_rad", "fine_start_orientation_tolerance_rad")):
            if errors[key] > self.value(setting):
                raise RuntimeError(f"Precise start {key} {errors[key]:.6g} exceeds {setting}={self.value(setting):.6g}")
        deadline = time.monotonic() + self.value("service_timeout_sec")
        while time.monotonic() < deadline:
            self.check_stop()
            try:
                transform = self.tf_buffer.lookup_transform("base_link", "fr5_tool_tcp", rclpy.time.Time())
                stamp = transform.header.stamp.sec * 10**9 + transform.header.stamp.nanosec
                age = (self.get_clock().now().nanoseconds - stamp) / 1e9
                if stamp > after_ns and 0 <= age <= 0.2:
                    tcp = np.array([transform.transform.translation.x,
                                    transform.transform.translation.y,
                                    transform.transform.translation.z])
                    tf_error = float(np.linalg.norm(tcp - self.data["positions"][0]))
                    errors["tf_position_error_m"] = tf_error
                    if tf_error > self.value("fine_start_position_tolerance_m"):
                        raise RuntimeError(
                            f"Fresh TF start error {tf_error:.6g} m exceeds "
                            f"{self.value('fine_start_position_tolerance_m'):.6g} m")
                    self.report["precise_start_verification"] = errors
                    self.save()
                    return
            except TransformException:
                pass
            rclpy.spin_once(self, timeout_sec=0.02)
        raise RuntimeError("Fresh base_link -> fr5_tool_tcp TF unavailable at precise start")

    def fine_align_start(self):
        errors = self.precise_start_errors()
        self.report["start_before_fine_alignment"] = errors
        if max(errors["joint_error_rad"], 0.0) > self.value("fine_start_max_correction_rad"):
            raise RuntimeError(
                f"Path-start joint error {errors['joint_error_rad']:.6f} rad exceeds "
                f"fine_start_max_correction_rad={self.value('fine_start_max_correction_rad'):.6f} rad")
        needs_correction = (
            errors["joint_error_rad"] > self.value("fine_start_joint_tolerance_rad")
            or errors["position_error_m"] > self.value("fine_start_position_tolerance_m")
            or errors["orientation_error_rad"] > self.value("fine_start_orientation_tolerance_rad"))
        finished_ns = 0
        if needs_correction:
            if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
                raise RuntimeError("Planning scene changed before fine start alignment")
            current = dict(zip(self.state.name, self.state.position))
            names = self.trajectory.joint_names
            trajectory = fine_alignment_trajectory(
                names, [current[j] for j in names], self.trajectory.points[0].positions,
                self.value("fine_start_duration_sec"))
            for _, q, velocity, acceleration in interpolation_samples(trajectory, 0.05, 0.001):
                require_positions(self.corridor, names, q, "fine start alignment")
                for joint, position, speed, accel in zip(names, q, velocity, acceleration):
                    low, high, max_speed, max_accel = self.limits[joint]
                    if (not low <= position <= high or abs(speed) > max_speed
                            or abs(accel) > max_accel):
                        raise RuntimeError("Fine start alignment exceeds joint limits")
                valid = self.service(GetStateValidity, "/check_state_validity", GetStateValidity.Request(
                    robot_state=self.robot_state(q), group_name="fairino5_v6_group"))
                if not valid.valid:
                    raise RuntimeError("Fine start alignment collides in the current scene")
            if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
                raise RuntimeError("Planning scene changed during fine start alignment check")
            goal = FollowJointTrajectory.Goal(trajectory=trajectory)
            goal.path_tolerance = [JointTolerance(name=j, position=0.01) for j in names]
            goal.goal_tolerance = [JointTolerance(
                name=j, position=self.value("fine_start_joint_tolerance_rad")) for j in names]
            goal.goal_time_tolerance.sec = 2
            self.report["status"] = "FINE_ALIGNING_PATH_START"
            self.save()
            self.get_logger().info("Fine-aligning path start to verified joint/TCP target")
            self.active_action = self.action
            self.goal_response = self.action.send_goal_async(goal)
            self.action_handle = self.wait(self.goal_response)
            if not self.action_handle.accepted:
                raise RuntimeError("Controller rejected fine start alignment")
            self.goal_result = self.action_handle.get_result_async()
            deadline = time.monotonic() + self.value("fine_start_duration_sec") + self.value("timeout_margin_sec")
            while not self.goal_result.done():
                self.check_stop()
                rclpy.spin_once(self, timeout_sec=0.02)
                if not self.fresh():
                    raise RuntimeError("Joint feedback stale during fine start alignment")
                if time.monotonic() > deadline:
                    raise TimeoutError("Fine start alignment timed out")
            result = self.wait(self.goal_result, 0)
            if (result.status != GoalStatus.STATUS_SUCCEEDED
                    or result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
                raise RuntimeError(f"Fine start alignment failed: {result.result.error_string}")
            finished_ns = self.get_clock().now().nanoseconds
            self.wait_state(after_ns=finished_ns)
        deadline = time.monotonic() + self.value("fine_start_settle_sec")
        while time.monotonic() < deadline:
            self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.02)
        self.wait_state()
        self.report["fine_start_correction_sent"] = needs_correction
        self.verify_precise_start(after_ns=finished_ns)

    def recheck_start_after_wait(self):
        """Re-verify the precise start after the Enter wait; re-align once if it drifted out.

        While holding, joint feedback can wander inside the controller goal tolerance
        (0.0002 rad), which alone can move the TCP across the 0.1 mm start gate.
        """
        try:
            self.verify_precise_start()
        except RuntimeError as error:
            if not str(error).startswith(("Precise start ", "Fresh TF start error ")):
                raise
            self.report["post_wait_realign_reason"] = str(error)
            self.save()
            self.get_logger().warn(
                f"Path start drifted while waiting for Enter; fine-aligning again: {error}")
            self.align_start_with_retry()

    def align_start_with_retry(self):
        """Retry one verified fine alignment if settling misses the precise start gate."""
        for attempt in (1, 2):
            try:
                self.fine_align_start()
                return
            except RuntimeError as error:
                if (attempt == 2 or not str(error).startswith(
                        ("Precise start ", "Fresh TF start error "))):
                    raise
                self.report["fine_start_retry_reason"] = str(error)
                self.save()
                self.get_logger().warn(
                    f"Precise path start was outside tolerance after alignment; "
                    f"settling and retrying once: {error}")
                deadline = time.monotonic() + self.value("fine_start_settle_sec")
                while time.monotonic() < deadline:
                    self.check_stop()
                    rclpy.spin_once(self, timeout_sec=0.02)
                self.wait_state()

    def validate_path(self):
        self.scene_start = self.scene()
        current_case = next((obj for obj in self.scene_start.world.collision_objects
                             if obj.id == "fr5_case"), None)
        current_case_hash = case_geometry_sha256(current_case) if current_case is not None else None
        if current_case_hash != self.preview.get("case_obstacle_sha256"):
            raise RuntimeError(
                "Case obstacle differs from the preview Planning Scene; "
                "apply case_obstacle.launch.py and rerun preview_path.launch.py")
        scene_hash = self.scene_hash(self.scene_start)
        self.wait_state()
        current = dict(zip(self.state.name, self.state.position))
        self.validation_start_positions = {j:current[j] for j in JOINTS}
        self.report["current_joint_positions_at_validation"] = self.validation_start_positions
        for index in (0, -1):
            self.verify_endpoint(self.trajectory.points[index].positions, index, 0.0001, 0.001)
        cache_key = self.validation_cache_key(scene_hash)
        if self.value("reuse_validation") and cache_key in self.cached_validations():
            self.recheck_files()
            self.report.update(validation_reused=True, validation_mode=self.value("validation_mode"),
                               scene_sha256=scene_hash, validation_start_drift_rad=0.0)
            self.get_logger().info(
                "This bundle already passed validation with the same Planning Scene, robot model "
                "and limits; skipping the spline re-check (reuse_validation:=false to force it)")
            return
        limits = np.array([self.limits[j] for j in self.trajectory.joint_names])
        normal_mode = self.settings["orientation_mode"] == "surface_normal"
        preferred = np.array(self.settings["preferred_direction_base"])
        preferred /= np.linalg.norm(preferred)
        maximum_normal_deviation = 0.0
        speed_profile = self.preview.get("speed_profile")
        variable_speed_profile = bool(speed_profile and speed_profile.get("mode") == "per_label")
        previous_tcp_sample = None
        planned_speed_samples, maximum_speed_error = 0, 0.0
        if normal_mode:
            path_points = np.asarray(self.data["positions"])
            surface_normals = np.asarray(self.data["surface_normals_base"])
        last_log = time.monotonic()
        full = self.value("validation_mode") == "full"
        service_interval = self.value("minimal_service_interval_sec")
        last_service_t, service_count = None, 0
        # Joint, dynamic and corridor limits on every sample at once. Collision/FK checks then run on
        # the samples before the first violation, so errors keep the per-sample order.
        times, positions, velocities, accelerations = interpolation_arrays(
            self.trajectory, self.value("validation_step_sec"), self.value("validation_joint_step_rad"))
        bad = (~np.all(np.isfinite(positions) & np.isfinite(velocities) & np.isfinite(accelerations), axis=1)
               | np.any(positions < limits[:,0]-1e-8, axis=1) | np.any(positions > limits[:,1]+1e-8, axis=1)
               | np.any(np.abs(velocities) > limits[:,2]*1.001, axis=1)
               | np.any(np.abs(accelerations) > limits[:,3]*1.001, axis=1)
               | corridor_violations(self.corridor, self.trajectory.joint_names, positions))
        count = int(np.argmax(bad)) if bad.any() else len(times)
        for index in range(count):
            t, q = float(times[index]), positions[index]
            if not self.service_check_due(full, t, last_service_t, service_interval):
                continue
            self.check_stop()
            last_service_t, service_count = t, service_count + 1
            # Send the collision and FK requests together and wait for both (one round trip).
            state = self.robot_state(q)
            validity = self.service_client(GetStateValidity, "/check_state_validity").call_async(
                GetStateValidity.Request(robot_state=state, group_name="fairino5_v6_group"))
            fk_reply = (self.service_client(GetPositionFK, "/compute_fk").call_async(self.fk_request(state))
                        if normal_mode or speed_profile else None)
            if not self.wait(validity).valid:
                raise ValueError(f"Trajectory collides or is invalid in current scene at {t:.6f}s")
            if fk_reply is not None:
                tcp_xyz, quat = self.fk_pose(self.wait(fk_reply))
            if speed_profile and not variable_speed_profile:
                if previous_tcp_sample is not None:
                    previous_time, previous_xyz = previous_tcp_sample
                    dt = t - previous_time
                    process_start = max(speed_profile["cruise_start_time_sec"],
                                        speed_profile.get("process_start_time_sec", 0.0))
                    process_end = min(speed_profile["cruise_end_time_sec"],
                                      speed_profile.get("process_end_time_sec", self.duration))
                    if dt > 1e-8 and process_start + 0.2 <= t <= process_end - 0.2:
                        tcp_speed = float(np.linalg.norm(tcp_xyz - previous_xyz) * 1000.0 / dt)
                        error = abs(tcp_speed - speed_profile["target_tcp_speed_mm_s"])
                        planned_speed_samples += 1
                        maximum_speed_error = max(maximum_speed_error, error)
                        if error > speed_profile["planned_tcp_speed_tolerance_mm_s"]:
                            raise ValueError(
                                f"Planned TCP speed differs from target by {error:.4f} mm/s at {t:.3f}s")
                previous_tcp_sample = (t, tcp_xyz)
            if normal_mode:
                axis = Rotation.from_quat(quat).apply([0., 0., 1.])
                tilt = math.degrees(math.acos(float(np.clip(np.dot(axis,preferred),-1.,1.))))
                nearest = int(np.argmin(np.sum((path_points-tcp_xyz)**2, axis=1)))
                deviation = math.degrees(math.acos(float(np.clip(
                    np.dot(axis, surface_normals[nearest]), -1., 1.))))
                maximum_normal_deviation = max(maximum_normal_deviation, deviation)
                if self.label_configs and "point_metadata" in self.data:
                    label = self.data["point_metadata"][nearest]["label"]
                    tilt_limit = self.label_configs[label]["max_tilt_deg"]
                    deviation_limit = self.label_configs[label]["max_surface_normal_deviation_deg"]
                else:
                    label = None
                    tilt_limit = self.settings["max_tilt_deg"]
                    deviation_limit = self.settings["max_surface_normal_deviation_deg"]
                if tilt > tilt_limit + 1e-6:
                    raise ValueError(
                        f"Controller spline exceeds label {label} tool tilt limit "
                        f"at {t:.6f}s: {tilt:.4f}deg")
                if deviation > deviation_limit+0.05:
                    raise ValueError(
                        f"Controller spline differs from the nearest CSV surface normal "
                        f"for label {label} at {t:.6f}s by {deviation:.4f}deg")
            if time.monotonic()-last_log > 5:
                self.get_logger().info(
                    f"Validating saved path: {t:.1f}/{self.duration:.1f}s ({index+1} samples)")
                last_log = time.monotonic()
        if count < len(times):
            t = times[count]
            require_positions(self.corridor, self.trajectory.joint_names, positions[count],
                              f"controller spline at {t:.6f}s")
            raise ValueError(f"Controller spline exceeds joint/dynamic limits at {t:.6f}s")
        maximum_v = float(np.max(np.abs(velocities), initial=0.0))
        maximum_a = float(np.max(np.abs(accelerations), initial=0.0))
        if self.scene_hash(self.scene()) != scene_hash:
            raise RuntimeError("Planning scene changed during validation; retry with a stable scene")
        if speed_profile and not variable_speed_profile and planned_speed_samples == 0:
            raise RuntimeError("No planned TCP cruise samples were validated")
        self.report.update(validation_mode="full" if full else "minimal",
                           validation_service_samples=service_count)
        self.report.update(validation_samples=count, max_velocity_rad_s=maximum_v,
                           max_acceleration_rad_s2=maximum_a, scene_sha256=scene_hash)
        if speed_profile:
            self.report.update(planned_tcp_speed_samples=planned_speed_samples,
                               planned_max_tcp_speed_error_mm_s=maximum_speed_error)
        if normal_mode:
            self.report["validated_max_surface_normal_deviation_deg"] = maximum_normal_deviation
        self.recheck_files()
        self.wait_state()
        current = dict(zip(self.state.name, self.state.position))
        drift = max(abs(current[j]-self.validation_start_positions[j]) for j in JOINTS)
        if drift > self.value("start_joint_tolerance_rad"):
            raise RuntimeError(f"Robot moved during validation by {drift:.6f} rad; stop it and retry")
        self.report["validation_start_drift_rad"] = drift
        self.report["validation_reused"] = False
        self.remember_validation(cache_key)

    def validation_cache_key(self, scene_hash):
        """Everything the spline re-check depends on beyond the hash-checked bundle files."""
        return digest(json.dumps({
            "trajectory_sha256": self.preview["execution_trajectory_sha256"],
            "scene_sha256": scene_hash,
            "kinematic_model_sha256": self.preview["kinematic_model_sha256"],
            "semantic_model_sha256": self.preview["semantic_model_sha256"],
            "joint_limits": self.limits,
            "validation": {key: self.value(key) for key in (
                "validation_mode", "minimal_service_interval_sec", "validation_step_sec",
                "validation_joint_step_rad")},
            "execute_code_sha256": digest(Path(__file__).read_bytes()),
        }, sort_keys=True).encode())

    def cached_validations(self):
        try:
            keys = json.loads((Path(self.reference_dir) / "validation_cache.json").read_text())["keys"]
        except (OSError, ValueError, KeyError, TypeError):
            return []
        return keys if isinstance(keys, list) else []

    def remember_validation(self, key):
        keys = [item for item in self.cached_validations() if item != key][-19:] + [key]
        try:
            atomic_write(Path(self.reference_dir) / "validation_cache.json",
                         json.dumps({"keys": keys}, indent=2) + "\n")
        except OSError as error:
            self.get_logger().warning(f"Could not record the validation for reuse: {error}")

    def wait_action_server(self, client, name):
        deadline = time.monotonic()+self.value("service_timeout_sec")
        while not client.server_is_ready():
            self.check_stop()
            if time.monotonic() > deadline:
                raise TimeoutError(f"Action unavailable: {name}")
            time.sleep(0.02)

    def move_joint_target(self, target, stage, execute, explicit_start=None, force_plan=False):
        """MoveIt plans a collision-aware joint-space approach; execute=False is plan-only."""
        corridor = getattr(self, "corridor", None)
        corridor_on_approach = bool(corridor and corridor["enabled"]
                                    and corridor["apply_to_approach"])
        if corridor_on_approach:
            require_positions(corridor, JOINTS, [target[j] for j in JOINTS],
                              f"{stage} target")
            if explicit_start is not None:
                require_positions(corridor, JOINTS,
                                  [explicit_start[j] for j in JOINTS],
                                  f"{stage} explicit start")
            elif self.fresh():
                current = dict(zip(self.state.name, self.state.position))
                require_positions(corridor, JOINTS, [current[j] for j in JOINTS],
                                  f"{stage} current state")
        if not force_plan and explicit_start is None and self.fresh():
            current = dict(zip(self.state.name, self.state.position))
            error = max(abs(current[j]-target[j]) for j in JOINTS)
            if error <= self.value("start_joint_tolerance_rad"):
                record = {"stage":stage, "execute":execute, "target_joint_positions":target.copy(),
                          "status":"ALREADY_AT_TARGET", "joint_error_rad":error}
                self.report.setdefault("approach_steps", []).append(record)
                if stage == "path_start" and execute:
                    self.verify_current(0, "start")
                self.get_logger().info(f"Approach {stage}: already at target ({error:.6f} rad)")
                self.save()
                return
        request_goal = MoveGroup.Goal()
        request = request_goal.request
        request.group_name = "fairino5_v6_group"
        request.pipeline_id = "ompl"
        request.num_planning_attempts = 3
        request.allowed_planning_time = 10.0
        request.max_velocity_scaling_factor = self.value("approach_scale")
        request.max_acceleration_scaling_factor = self.value("approach_scale")
        request.start_state.is_diff = True
        if explicit_start is not None:
            request.start_state.joint_state.name = list(JOINTS)
            request.start_state.joint_state.position = [explicit_start[j] for j in JOINTS]
        request.workspace_parameters.header.frame_id = "base_link"
        for axis in "xyz":
            setattr(request.workspace_parameters.min_corner, axis, -2.0)
            setattr(request.workspace_parameters.max_corner, axis, 2.0)
        # Plan to within 0.0002 rad so the planned end stays well inside start_joint_tolerance_rad.
        request.goal_constraints = [Constraints(name=stage, joint_constraints=[
            JointConstraint(joint_name=j, position=target[j], tolerance_above=APPROACH_GOAL_TOLERANCE_RAD,
                            tolerance_below=APPROACH_GOAL_TOLERANCE_RAD, weight=1.0) for j in JOINTS])]
        if corridor_on_approach:
            request.path_constraints = Constraints(name="bag_joint_corridor", joint_constraints=[
                JointConstraint(joint_name=name, position=middle,
                                tolerance_above=tolerance, tolerance_below=tolerance,
                                weight=1.0)
                for name, middle, tolerance in constraint_specs(corridor)
            ])
        request_goal.planning_options.plan_only = not execute
        request_goal.planning_options.planning_scene_diff.is_diff = True
        request_goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        self.wait_action_server(self.move_action, "/move_action")
        self.check_stop()
        self.get_logger().info(f"{'Moving' if execute else 'Planning'} approach: {stage}")
        self.active_action = self.move_action
        self.goal_response = self.move_action.send_goal_async(request_goal)
        if execute:
            self.report["goal_sent"] = True
            self.report["approach_goal_sent"] = True
            self.report["current_approach_stage"] = stage
        self.report.setdefault("approach_steps", []).append({
            "stage":stage, "execute":execute, "target_joint_positions":target.copy(), "status":"REQUESTED"})
        self.save()

        self.action_handle = self.wait(self.goal_response, self.value("service_timeout_sec"))
        if not self.action_handle.accepted:
            raise RuntimeError(f"MoveIt rejected approach step: {stage}")
        self.goal_result = self.action_handle.get_result_async()
        deadline = time.monotonic()+120.0
        state_before = self.get_clock().now().nanoseconds
        while not self.goal_result.done() and time.monotonic() < deadline:
            self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.02)
            if execute and not self.fresh():
                raise RuntimeError(f"Joint feedback became stale during approach: {stage}")
        if not self.goal_result.done():
            raise TimeoutError(f"MoveIt approach timed out: {stage}")
        response = self.wait(self.goal_result, 0)
        if (response.status != GoalStatus.STATUS_SUCCEEDED
                or response.result.error_code.val != MoveItErrorCodes.SUCCESS):
            raise RuntimeError(f"MoveIt approach failed at {stage}: status={response.status}, code={response.result.error_code.val}")
        record = self.report["approach_steps"][-1]
        record.update(status="SUCCEEDED", moveit_error_code=response.result.error_code.val)
        if execute:
            self.wait_state(after_ns=state_before)
            current = dict(zip(self.state.name, self.state.position))
            record["joint_error_at_action_success_rad"] = max(
                abs(current[j]-target[j]) for j in JOINTS)
            finished_ns = self.get_clock().now().nanoseconds
            deadline = time.monotonic() + max(0.5, self.value("fine_start_settle_sec"))
            while time.monotonic() < deadline:
                self.check_stop()
                rclpy.spin_once(self, timeout_sec=0.02)
            self.wait_state(after_ns=finished_ns)
            current = dict(zip(self.state.name, self.state.position))
            joint_errors = {j: abs(current[j]-target[j]) for j in JOINTS}
            error = max(joint_errors.values())
            record["final_joint_errors_rad"] = joint_errors
            record["final_joint_error_rad"] = error
            if error > self.value("start_joint_tolerance_rad"):
                raise RuntimeError(f"Approach {stage} ended {error:.6f} rad from its target")
            if stage == "path_start":
                self.verify_current(0, "start")
            self.report.pop("current_approach_stage", None)
        self.save()

    def settle_and_retry_path_start(self, path_start):
        """Give an imprecise MoveIt approach one collision-aware retry before fine alignment."""
        def settle():
            deadline = time.monotonic() + max(0.5, self.value("fine_start_settle_sec"))
            while time.monotonic() < deadline:
                self.check_stop()
                rclpy.spin_once(self, timeout_sec=0.02)
            self.wait_state()

        settle()
        errors = self.precise_start_errors()
        self.report["start_after_approach_settle"] = errors
        self.save()
        if errors["joint_error_rad"] <= self.value("fine_start_max_correction_rad"):
            return
        self.get_logger().warn(
            f"Path-start approach left {errors['joint_error_rad']:.6f} rad joint error; "
            "retrying one collision-aware MoveIt approach before fine alignment")
        self.recheck_files()
        if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
            raise RuntimeError("Planning scene changed before path-start approach retry")
        self.move_joint_target(path_start, "path_start", execute=True, force_plan=True)
        settle()
        self.report["start_after_approach_retry"] = self.precise_start_errors()
        self.save()

    def load_init_set(self):
        """Fixed start/end joint pose saved by init_set_save; part of the hashed inputs."""
        path = Path(self.value("init_set_file")).expanduser().absolute()
        if not path.is_file():
            raise ValueError(missing_init_set_message(path) + " or set use_init_set:=false")
        init_set = parse_init_set(self.checked_file(path), path, self.corridor)
        self.report["init_set_file"] = str(path)
        return init_set

    @staticmethod
    def service_check_due(full, t, last_t, interval):
        """Collision/FK checks on every sample in full mode, else at most once per interval."""
        return full or last_t is None or t - last_t >= interval - 1e-9

    def checked_dispense_windows(self, profile, selected_labels):
        """Return preview dispense windows after checking they split at trajectory stops."""
        windows = profile.get("dispense_windows")
        if not isinstance(windows, list) or not windows:
            raise ValueError("Reference has no dispense_windows; rerun preview_path.launch.py "
                             "or set dispense_enabled:=false")
        if [item.get("id") for item in windows] != list(selected_labels):
            raise ValueError("Reference dispense windows disagree with the selected labels")
        last, previous_off = len(self.trajectory.points) - 1, 0
        for item in windows:
            on, off = item.get("on_sample"), item.get("off_sample")
            if (not isinstance(on, int) or not isinstance(off, int)
                    or not previous_off < on < off <= last):
                raise ValueError(f"Label {item.get('id')} dispense window is out of order")
            boundaries = [on, off]
            if "retract_sample" in item:
                retract = item["retract_sample"]
                if not isinstance(retract, int) or not off < retract <= last:
                    raise ValueError(f"Label {item.get('id')} retract stop is out of order")
                boundaries.append(retract)
                off = retract
            for index in boundaries:
                if any(abs(value) > 1e-9 for value in self.trajectory.points[index].velocities):
                    raise ValueError(f"Label {item['id']} dispense boundary {index} is not a stop")
            previous_off = off
        return [dict(item) for item in windows]

    @staticmethod
    def segment_plan(windows, last_sample):
        """Ordered (kind, label, start, end) moves: approach, dispense stroke, retract, ..., tail.

        With retract stops a label is approach (move) -> dispense -> retract; the next
        label's move starts at that retract stop, where execution can wait for Enter.
        """
        if not windows:
            return [{"kind": "move", "label": None, "start": 0, "end": last_sample}]
        segments, start = [], 0
        for item in windows:
            segments.append({"kind": "move", "label": item["id"], "start": start, "end": item["on_sample"]})
            segments.append({"kind": "dispense", "label": item["id"],
                             "start": item["on_sample"], "end": item["off_sample"]})
            start = item["off_sample"]
            if "retract_sample" in item:
                segments.append({"kind": "retract", "label": item["id"],
                                 "start": start, "end": item["retract_sample"]})
                start = item["retract_sample"]
        if start < last_sample:
            segments.append({"kind": "move", "label": windows[-1]["id"], "start": start, "end": last_sample})
        return segments

    @staticmethod
    def segment_trajectory(trajectory, start, end):
        """Points (start, end] re-timed from the at-rest start sample."""
        if not 0 <= start < end < len(trajectory.points):
            raise ValueError(f"Invalid trajectory segment {start}->{end}")
        base = trajectory.points[start].time_from_start
        base_ns = base.sec * 10**9 + base.nanosec
        segment = JointTrajectory(joint_names=list(trajectory.joint_names))
        for point in trajectory.points[start + 1:end + 1]:
            copy_point = copy.deepcopy(point)
            elapsed = point.time_from_start.sec * 10**9 + point.time_from_start.nanosec - base_ns
            copy_point.time_from_start.sec, copy_point.time_from_start.nanosec = divmod(elapsed, 10**9)
            segment.points.append(copy_point)
        return segment, base_ns / 1e9

    def on_dispense_state(self, message):
        self.dispense_state = bool(message.data)

    def dispense_heartbeat(self):
        if self.dispense_do and self.dispense_active:
            self.dispense_cmd_pub.publish(Bool(data=True))

    def check_dispenser(self):
        """Require the dispenser service and latched state when the DO will be driven."""
        enabled = self.value("dispense_enabled")
        has_windows = bool(self.dispense_windows)
        self.dispense_do = (enabled and has_windows
                            and (not self.mock_hardware or self.value("dispense_with_mock")))
        output = ("DISABLED" if not enabled else "NO_DISPENSE_DATA" if not has_windows
                  else "REAL" if self.dispense_do else "SIMULATED")
        self.report.update(dispense_enabled=enabled, dispense_mock_hardware=self.mock_hardware,
                           dispense_output=output)
        if output == "NO_DISPENSE_DATA":
            self.get_logger().warn("Path has no AIglass dispense rows; executing without the dispenser")
        elif output == "SIMULATED":
            self.get_logger().warn("Mock hardware: dispenser steps are SIMULATED (no DO output)")
        if not self.dispense_do:
            return
        self.dispense_set_client = self.create_client(SetBool, "/dispense/set")
        deadline = time.monotonic() + self.value("service_timeout_sec")
        while not self.dispense_set_client.service_is_ready() or self.dispense_state is None:
            self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.02)
            if time.monotonic() >= deadline:
                raise TimeoutError("Dispenser /dispense/set or /dispense/state unavailable; "
                                   "is dispense.service running on ROS_DOMAIN_ID 119?")
        self.report["dispenser_state_at_check"] = self.dispense_state

    def dispense_switch(self, on, label):
        """Switch the dispenser and wait for its confirmed state; records a timing event."""
        event = {"label": label, "on": on, "command_utc": datetime.now(timezone.utc).isoformat()}
        self.report.setdefault("dispense_events", []).append(event)
        if not self.dispense_do:
            event["output"] = "SIMULATED" if self.value("dispense_enabled") else "DISABLED"
            self.dispense_active = self.dispense_expect_on = on
            self.save()
            return
        sent = time.monotonic()
        self.dispense_expect_on = False
        self.dispense_active = on
        if not on:
            self.dispense_cmd_pub.publish(Bool(data=False))
        reply = self.wait(self.dispense_set_client.call_async(SetBool.Request(data=on)),
                          self.value("dispense_confirm_timeout_sec"))
        if not reply.success:
            raise RuntimeError(f"Dispenser {'ON' if on else 'OFF'} failed: {reply.message}")
        deadline = sent + self.value("dispense_confirm_timeout_sec")
        while self.dispense_state is not on:
            self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.01)
            if time.monotonic() > deadline:
                raise TimeoutError(f"Dispenser state did not confirm {'ON' if on else 'OFF'}")
        event.update(output="REAL", confirmed_utc=datetime.now(timezone.utc).isoformat(),
                     confirm_latency_sec=time.monotonic() - sent)
        self.dispense_expect_on = on
        self.save()

    def dispense_off_safely(self):
        """Best-effort OFF on any exit path; never raises."""
        self.dispense_active = self.dispense_expect_on = False
        if not self.dispense_do:
            return True
        try:
            self.dispense_cmd_pub.publish(Bool(data=False))
            reply = self.wait(self.dispense_set_client.call_async(SetBool.Request(data=False)),
                              self.value("dispense_confirm_timeout_sec"), cleanup=True)
            self.report["dispense_final_off"] = bool(reply.success)
            return bool(reply.success)
        except Exception as error:
            self.report["dispense_final_off_error"] = str(error)
            return False

    def pause(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.02)
            self.check_dispense_holding()
        if not self.fresh():
            self.wait_state()

    def check_dispense_holding(self):
        if self.dispense_expect_on and self.dispense_do and self.dispense_state is not True:
            raise RuntimeError("Dispenser turned OFF unexpectedly while dispensing")

    def verify_boundary(self, sample):
        """Check joints and FK TCP at an intermediate stop against the saved Reference sample."""
        # The robot is stopped here. A short hold-up of this thread just before (busy disk or
        # CPU) leaves the last /joint_states older than state_max_age_sec although the driver
        # keeps publishing, so wait for a new one; wait_state still fails after
        # service_timeout_sec when feedback is really gone (2026-11-01).
        self.wait_state(after_ns=self.get_clock().now().nanoseconds)
        values = dict(zip(self.state.name, self.state.position))
        positions = [values[j] for j in self.trajectory.joint_names]
        joint_error = max(abs(a-b) for a, b in zip(positions, self.trajectory.points[sample].positions))
        if joint_error > self.value("boundary_joint_tolerance_rad"):
            raise ValueError(f"Joints differ from stop sample {sample} by {joint_error:.6f} rad")
        xyz, _ = self.fk(positions)
        row = self.reference_tcp_rows[sample]
        distance = float(np.linalg.norm(xyz - [float(row[f"{axis}_m"]) for axis in "xyz"]))
        if distance > self.value("goal_position_tolerance_m"):
            raise ValueError(f"TCP differs from stop sample {sample} by {distance*1000:.3f} mm")
        return {"joint_error_rad": joint_error, "position_error_m": distance}

    def wait_for_label_confirmation(self, label, finished=None):
        if self.confirmation_input is None:
            raise RuntimeError("Interactive terminal was not opened before execution")
        self.discard_pending_input()
        self.report.update(status="WAITING_FOR_LABEL_CONFIRMATION", waiting_label=label)
        self.save()
        if finished is None:
            message = f"At label {label} dispense start and holding. Press Enter to dispense label {label}"
        else:
            message = (f"Label {finished} done; holding at its retract point. "
                       f"Press Enter to move to and run label {label}")
        self.get_logger().warn(f"{message}; Ctrl+C to abort.")
        while True:
            self.check_stop()
            readable, _, _ = select.select([self.confirmation_input], [], [], 0.05)
            rclpy.spin_once(self, timeout_sec=0.0)
            if readable:
                if self.confirmation_input.readline() == "":
                    raise RuntimeError(f"Terminal input closed before Enter; label {label} was not started")
                break
        self.wait_state()
        self.recheck_files()
        if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
            raise RuntimeError(f"Planning scene changed while waiting at label {label}; rerun validation")
        self.report.pop("waiting_label", None)
        self.report["status"] = "EXECUTING"

    def run_segment(self, segment):
        """Send one stop-to-stop part of the saved trajectory and wait for its result.

        The robot is at rest at every segment start, so a short gap in /joint_states there is
        waited out (wait_state) instead of failing; only a gap during motion aborts.
        """
        entered = time.monotonic()
        self.wait_state()
        feedback_ready = time.monotonic()
        trajectory, offset = self.segment_trajectory(self.trajectory, segment["start"], segment["end"])
        last = trajectory.points[-1].time_from_start
        duration = last.sec + last.nanosec / 1e9
        goal = FollowJointTrajectory.Goal(trajectory=trajectory)
        goal.path_tolerance = [JointTolerance(name=j, position=self.value("path_joint_tolerance_rad")) for j in JOINTS]
        goal.goal_tolerance = [JointTolerance(name=j, position=self.value("goal_joint_tolerance_rad")) for j in JOINTS]
        seconds = self.value("goal_time_tolerance_sec")
        goal.goal_time_tolerance.sec, goal.goal_time_tolerance.nanosec = divmod(round(seconds*1e9), 10**9)
        self.segment_time_offset = offset
        self.latest_path_feedback = None
        self.goal_response = self.action_handle = self.goal_result = None
        self.active_action = self.action
        self.goal_response = self.action.send_goal_async(goal, feedback_callback=self.on_path_feedback)
        self.report.update(status="EXECUTING", goal_sent=True, path_goal_sent=True)
        self.action_handle = self.wait(self.goal_response)
        if not self.action_handle.accepted:
            raise RuntimeError("Trajectory controller rejected the goal")
        accepted = time.monotonic()
        timing = {"wait_feedback_sec": feedback_ready - entered, "goal_accept_sec": accepted - feedback_ready}
        if accepted - entered > 1.0:
            self.report.setdefault("slow_segment_starts", []).append(
                {"label": segment["label"], "kind": segment["kind"], **timing})
            self.get_logger().warn(
                f"Segment {segment['kind']} label {segment['label']} started late: waited "
                f"{timing['wait_feedback_sec']:.2f} s for fresh joint feedback, "
                f"{timing['goal_accept_sec']:.2f} s for goal acceptance")
        self.path_tracking_active = True
        if self.path_tracking_start is None:
            self.path_tracking_start = time.monotonic()
            self.report["tracking_started_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.goal_result = self.action_handle.get_result_async()
        deadline = time.monotonic()+duration+seconds+self.value("timeout_margin_sec")
        while not self.goal_result.done():
            self.check_stop()
            rclpy.spin_once(self, timeout_sec=0.02)
            self.check_dispense_holding()
            if not self.fresh() and not self.catch_up_state():
                raise RuntimeError(
                    f"Joint feedback became stale during execution: last /joint_states "
                    f"{time.monotonic() - self.received_at:.2f} s ago")
            if time.monotonic() > deadline:
                raise TimeoutError("Trajectory execution timed out")
        result = self.wait(self.goal_result, 0)
        self.path_tracking_active = False
        self.report.update(terminal_action_status=result.status, controller_error_code=result.result.error_code,
                           controller_error_string=result.result.error_string)
        if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(f"Trajectory failed: status={result.status}, code={result.result.error_code}, {result.result.error_string}")
        self.wait_state(after_ns=self.get_clock().now().nanoseconds)
        self.goal_response = self.action_handle = self.goal_result = None
        return {"kind": segment["kind"], "label": segment["label"], "start_sample": segment["start"],
                "end_sample": segment["end"], "trajectory_start_sec": offset, "duration_sec": duration,
                "finished_utc": datetime.now(timezone.utc).isoformat()}

    def plan_approaches(self):
        """Check the direct current-state to path-start approach."""
        self.report["status"] = "PLANNING_APPROACHES"
        path_start = {j:self.trajectory.points[0].positions[self.trajectory.joint_names.index(j)] for j in JOINTS}
        if getattr(self, "init_set", None) is None:
            self.move_joint_target(path_start, "path_start", execute=False)
            self.report["approach_plans_checked"] = True
            self.get_logger().info(
                "Direct path-start approach is collision-aware and planned")
            return
        path_end = {j:self.trajectory.points[-1].positions[self.trajectory.joint_names.index(j)] for j in JOINTS}
        self.move_joint_target(self.init_set, "init_set_start", execute=False)
        self.move_joint_target(path_start, "path_start", execute=False, explicit_start=self.init_set)
        self.move_joint_target(self.init_set, "init_set_end", execute=False, explicit_start=path_end)
        self.report["approach_plans_checked"] = True
        self.get_logger().info(
            "init_set -> path start and path end -> init_set approaches are collision-aware and planned")

    def cancel_pending(self):
        if self.goal_response is None:
            return True
        try:
            timeout = self.value("cancel_timeout_sec")
            if self.action_handle is None:
                self.action_handle = self.wait(self.goal_response, timeout, cleanup=True)
            if not self.action_handle.accepted:
                return True
            if self.goal_result is None:
                self.goal_result = self.action_handle.get_result_async()
            if not self.goal_result.done():
                self.report["cancel_requested"] = True
                reply = self.wait(self.action_handle.cancel_goal_async(), timeout, cleanup=True)
                self.report["cancel_acknowledged"] = bool(reply.goals_canceling)
            result = self.wait(self.goal_result, timeout, cleanup=True)
            self.report["terminal_action_status"] = result.status
            return result.status in (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED)
        except Exception as error:
            self.report["cancel_error"] = str(error)
            return False

    def execute(self):
        self.open_confirmation_terminal()
        self.check_controller()
        self.wait_action_server(self.action, "/fairino5_controller/follow_joint_trajectory")
        self.recheck_files()
        if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
            raise RuntimeError("Planning scene changed before execution; rerun validation")
        self.wait_state()
        current = dict(zip(self.state.name, self.state.position))
        drift = max(abs(current[j]-self.validation_start_positions[j]) for j in JOINTS)
        if drift > self.value("start_joint_tolerance_rad"):
            raise RuntimeError(f"Robot moved after validation by {drift:.6f} rad; stop it and retry")

        # Go directly from the current state to the exact first IK state.
        self.recheck_files()
        if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
            raise RuntimeError("Planning scene changed before the path-start approach")
        if self.init_set is not None:
            self.report["status"] = "MOVING_TO_INIT_SET"
            self.move_joint_target(self.init_set, "init_set_start", execute=True)
        path_start = {j:self.trajectory.points[0].positions[self.trajectory.joint_names.index(j)] for j in JOINTS}
        self.report["status"] = "APPROACHING_PATH_START"
        self.move_joint_target(path_start, "path_start", execute=True)
        self.settle_and_retry_path_start(path_start)
        self.align_start_with_retry()
        self.report["approach_complete"] = True
        self.recheck_files()
        if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
            raise RuntimeError("Planning scene changed before path execution")
        if self.value("wait_for_enter_at_path_start"):
            self.wait_for_path_confirmation()
        else:
            self.verify_precise_start()
        self.check_stop()
        self.run_segments()
        if self.init_set is not None:
            self.recheck_files()
            if self.scene_hash(self.scene()) != self.report["scene_sha256"]:
                raise RuntimeError("Planning scene changed before the return to init_set")
            self.report["status"] = "RETURNING_TO_INIT_SET"
            self.move_joint_target(self.init_set, "init_set_end", execute=True)

        self.report["status"] = "SUCCEEDED"

    def run_segments(self):
        """Run approach/stroke segments, switching the dispenser at each stroke's stops."""
        if self.dispense_do and self.dispense_state is not False:
            self.dispense_switch(False, None)
        segments = self.segment_plan(self.dispense_windows, len(self.trajectory.points) - 1)
        confirmed_at_start = self.value("wait_for_enter_at_path_start")
        self.report["segments"] = []
        self.get_logger().warn(
            f"EXECUTING saved TCP path: {self.duration:.2f}s, {len(self.trajectory.points)} points, "
            f"{len(segments)} segments, dispenser {self.report.get('dispense_output', 'DISABLED')}")
        wait_each = self.value("wait_for_enter_each_label")
        # New bundles stop at each retract: wait there, then move to the next label.
        # Older bundles without retract stops wait at the next label's dispense start.
        wait_at_retract = any("retract_sample" in item for item in self.dispense_windows)
        for index, segment in enumerate(segments):
            label = segment["label"]
            previous = segments[index - 1] if index else None
            if (wait_each and wait_at_retract and segment["kind"] == "move"
                    and previous is not None and previous["kind"] == "retract"):
                self.wait_for_label_confirmation(label, previous["label"])
                self.report["segments"][-1]["boundary_verification"] = self.verify_boundary(segment["start"])
            if segment["kind"] == "dispense":
                self.report["segments"][-1]["boundary_verification"] = self.verify_boundary(segment["start"])
                first_label = segment["label"] == self.dispense_windows[0]["id"]
                if (wait_each and not wait_at_retract
                        and not (first_label and confirmed_at_start)):
                    self.wait_for_label_confirmation(label)
                    self.report["segments"][-1]["boundary_verification"] = self.verify_boundary(segment["start"])
                self.dispense_switch(True, label)
                # The label YAML may hold longer at its own start (U/ㄱ strokes cut out by
                # split_path_strokes.py); otherwise the launch setting applies to every label.
                config = (getattr(self, "label_configs", None) or {}).get(label) or {}
                hold = config.get("dispense_on_dwell_sec")
                if hold is None:
                    hold = self.value("dispense_on_dwell_sec")
                self.pause(hold)
                self.get_logger().info(f"Label {label}: dispensing stroke (held {hold:g} s after ON)")
            record = self.run_segment(segment)
            if segment["kind"] == "dispense":
                record["dispense_on_dwell_sec"] = hold
            self.report["segments"].append(record)
            if segment["kind"] == "dispense":
                self.dispense_switch(False, label)
                self.pause(self.value("dispense_off_dwell_sec"))
            self.save()
        self.verify_current(-1, "goal")


def main(args=None):
    # Seconds per pre-execution check stage, logged before check_only ends or motion starts
    # (node = node creation after the module imports; rclpy is already up when run as a script).
    stage_start = time.monotonic()
    timing = {}
    def lap(name):
        nonlocal stage_start
        now = time.monotonic()
        timing[name], stage_start = now - stage_start, now
    if not rclpy.ok():
        os.environ["ROS_DOMAIN_ID"] = "119"
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    previous = {}
    code = 1
    try:
        node = ExecutePath()
        discovery_node = globals().pop("DISCOVERY_NODE", None)
        if discovery_node is not None:
            discovery_node.destroy_node()
        def request_stop(signum, frame):
            node.stop_requested = True
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, request_stop)
        lap("node")
        node.load_bundle()
        lap("load_bundle")
        node.check_model()
        lap("check_model")
        node.validate_path()
        lap("validate_path")
        node.plan_approaches()
        lap("plan_approaches")
        node.check_dispenser()
        lap("check_dispenser")
        node.report["check_timing_sec"] = timing
        node.get_logger().info(
            "Check timing (s): " + ", ".join(f"{name} {seconds:.2f}" for name, seconds in timing.items())
            + f"; total {sum(timing.values()):.2f}")
        if node.value("check_only"):
            node.report["status"] = "CHECKED"
            node.get_logger().info(
                "Path and direct start approach checked; check_only sends no motion goal")
        else:
            node.execute()
        code = 0
    except Exception as error:
        if node is not None:
            node.report.update(status="INTERRUPTED" if isinstance(error,InterruptedError) else "FAILED", detail=str(error))
            node.dispense_off_safely()
            if not node.cancel_pending():
                node.report["status"] = "UNKNOWN"
                node.get_logger().error("Goal termination was NOT confirmed; check actual robot before retrying")
            node.get_logger().error(str(error))
        else:
            print(f"execute_path initialization failed: {error}", flush=True)
    finally:
        if node is not None:
            node.dispense_off_safely()
            node.finalize_tracking()
            node.save(sync=True)
            node.get_logger().info(f"{node.report['status']}: {node.run_dir / 'result.json'}")
            if node.confirmation_input is not None:
                node.confirmation_input.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for sig, handler in previous.items():
            signal.signal(sig,handler)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
