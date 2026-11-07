#!/usr/bin/env python3
"""Visualize and plan a saved-TCP CSV path. No motion action clients exist here."""

# Run as a node: join DDS before the imports below so that discovering MoveIt overlaps them.
# A new Fast DDS participant usually misses the peers' immediate replies and finds each one
# only at its next periodic announcement (up to 3 s).
if __name__ == "__main__":
    import os
    import rclpy
    os.environ["ROS_DOMAIN_ID"] = "119"
    rclpy.init()
    # Holds the context's participant until PreviewPath exists; ignores the launch's node remap.
    DISCOVERY_NODE = rclpy.create_node("preview_path_discovery", use_global_arguments=False,
                                       enable_rosout=False, start_parameter_services=False)
import bisect
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
import uuid
import xml.etree.ElementTree as ET
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import Constraints, DisplayTrajectory, JointConstraint, PlanningSceneComponents
from moveit_msgs.srv import (GetCartesianPath, GetPlanningScene, GetPositionFK,
                             GetPositionIK, GetStateValidity)
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from ament_index_python.packages import get_package_share_directory
from capture_start import atomic_write
from chain_fk import ChainFK, rotation_quaternions
from case_obstacle import case_geometry_sha256
from path_preview_data import load_path, extend_motion_path
from path_preview_orientation import DEFAULTS as ORIENTATION_DEFAULTS
from path_trajectory import (digest, model_fingerprint, semantic_fingerprint, pack_trajectory,
                             interpolation_samples, remove_redundant_tcp_samples,
                             retime_for_tcp_speed, retime_for_label_speeds,
                             project_point_to_polyline, stale_tool_joints, tool_tcp_z_mm)
from label_path_config import (load_label_configs, should_publish_quaternion_csvs,
                               write_quaternion_csvs)
from joint_corridor import (CORRIDOR_DEFAULTS, CORRIDOR_KEYS, constraint_specs,
                            parse_joint_corridor, require_positions,
                            validate_against_robot_limits)

JOINTS = [f"j{i}" for i in range(1, 7)]

# High-contrast, stable colours for selected label paths in RViz.  Keeping the
# mapping based on the label number makes label 3 look the same whether it is
# previewed by itself or as part of ``id:=1-3``.
LABEL_COLORS = (
    (0.95, 0.15, 0.15),  # red
    (0.10, 0.85, 0.25),  # green
    (0.15, 0.45, 1.00),  # blue
    (1.00, 0.65, 0.05),  # orange
    (0.80, 0.25, 0.90),  # purple
    (0.05, 0.80, 0.80),  # cyan
    (1.00, 0.35, 0.60),  # pink
    (0.60, 0.80, 0.10),  # lime
)


def label_color(label):
    """Return the persistent RViz colour assigned to one CSV label."""
    return LABEL_COLORS[(int(label) - 1) % len(LABEL_COLORS)]


class PreviewPath(Node):
    def __init__(self):
        super().__init__("preview_path")
        self.created_at = time.monotonic()
        defaults = {
            "id": "all", "id_real": "", "csv_file": "", "start_pose_file": "", "label_path_dir": "",
            "csv_x_axis": "+x", "csv_z_axis": "+z", "csv_to_base_yaw_deg": 0.0,
            "csv_coordinate_mode": "anchor_first", "required_tool_link": "",
            "output_dir": str(Path.cwd() / "captures/path_preview"),
            "reference_dir": str(Path.cwd() / "captures/reference"), "check_moveit": True,
            "step_between_labels": True,
            "max_step_m": 0.002, "max_joint_step_rad": 0.35, "scale": 0.05,
            "target_tcp_speed_mm_s": 1.5, "tcp_acceleration_mm_s2": 0.2,
            "default_approach_speed_m_s": 0.10, "default_retreat_speed_m_s": 0.08,
            "planned_tcp_speed_tolerance_mm_s": 0.01,
            # >0: cap every joint's planned speed (rad/s) so the real robot's tracking lag
            # stays inside path_joint_tolerance_rad; 0 keeps only the MoveIt velocity limits.
            "tracking_joint_speed_rad_s": 0.0,
            # >0: thin approach/retract knots while the TCP stays within this distance (mm)
            # and orientation (deg) of the dense Cartesian path; 0 keeps every sample.
            "move_knot_tolerance_mm": 0.0, "move_knot_orientation_tolerance_deg": 0.2,
            # The planned-sample tilt check uses offline chain FK; MoveIt /compute_fk re-checks
            # it at both ends and every Nth sample (1 = every sample, ~1.5 ms each).
            "tilt_fk_check_stride": 25,
            # Resend a read-only MoveIt request that got no reply within this many seconds.
            "service_attempt_sec": 30.0,
            # true: refuse to plan unless the fr5_case obstacle is in the Planning Scene
            # (a restarted robot launch starts without it until case_obstacle.launch.py runs).
            "require_case_obstacle": False,
            "use_lead_segments": False, "lead_distance_factor": 1.1,
            "max_process_duration_sec": 60.0,
            "service_timeout_sec": 30.0, "settings_file": "", "interactive_tty_path": "",
            "exit_after_plan": False,
            **CORRIDOR_DEFAULTS,
            **ORIENTATION_DEFAULTS,
        }
        for name, default in defaults.items():
            self.declare_parameter(name, default)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, "/fr5/path_preview/markers", qos)
        self.status_pub = self.create_publisher(String, "/fr5/path_preview/status", qos)
        self.display_pub = self.create_publisher(DisplayTrajectory, "/fr5/path_preview/display_trajectory", qos)
        self.joint_state = None
        self.create_subscription(JointState, "/joint_states", self.on_state, qos_profile_sensor_data)
        self.markers = None
        # The playback position marker has to be perceptibly continuous while
        # RViz is animating a label trajectory.
        self.create_timer(0.1, self.publish_markers)
        root = Path(self.value("output_dir")).expanduser().absolute()
        self.run_dir = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex[:6])
        self.reference_root = Path(self.value("reference_dir")).expanduser().absolute()
        self.reference_run_dir = self.reference_root / self.run_dir.name
        self.reference_files_ready = False
        self.reference_publish_latest = False
        self.execution_bundle_requested = False
        self.report = {
            "schema_version": 1, "status": "LOADING", "preview_only": True, "execution_requested": False,
            "reference_frame": "base_link", "tcp_frame": "fr5_tool_tcp",
            "orientation_mode": self.value("orientation_mode"), "csv_x_axis": self.value("csv_x_axis"),
            "csv_z_axis": self.value("csv_z_axis"),
            "csv_to_base_yaw_deg": self.value("csv_to_base_yaw_deg"),
            "scope": "Selected CSV process path only; nozzle ON/OFF is externally controlled. Collision checking is sampled and limited to the registered scene.",
        }
        self.data = None
        self.corridor = None
        self.label_bundle = None
        self.step_terminal = None
        # Set only for the interactive N-M/all preview.  It is deliberately
        # display-only: it cannot alter the stored path or execute a robot.
        self.playback = None

    def value(self, name):
        return self.get_parameter(name).value

    def on_state(self, message):
        if len(message.name) != len(message.position) or len(set(message.name)) != len(message.name):
            return
        values = dict(zip(message.name, message.position))
        if all(j in values and math.isfinite(values[j]) for j in JOINTS):
            self.joint_state = message

    def fresh_state(self):
        if self.joint_state is None:
            return False
        stamp = self.joint_state.header.stamp
        age = (self.get_clock().now().nanoseconds - stamp.sec*10**9 - stamp.nanosec) / 1e9
        return 0 <= age <= 0.5

    def service(self, kind, name, request):
        """Call a MoveIt service; resend once per service_attempt_sec when no reply arrives.

        One client per service for the whole run: verify_planned_tilt calls /compute_fk once
        per planned sample, and a fresh client each time waits for DDS discovery (0.1-0.2 s).
        Right after a robot launch starts, a request can be accepted but never answered;
        every service used here is read-only, so it is resent through a new client.
        """
        timeout = self.value("service_timeout_sec")
        attempt_timeout = min(timeout, self.value("service_attempt_sec"))
        clients = self.__dict__.setdefault("service_clients", {})
        deadline = time.monotonic() + timeout
        attempt = 0
        while True:
            attempt += 1
            if name not in clients:
                client = self.create_client(kind, name)
                if not client.wait_for_service(timeout_sec=max(0.1, deadline - time.monotonic())):
                    self.destroy_client(client)
                    raise RuntimeError(f"Service unavailable: {name}")
                clients[name] = client
            future = clients[name].call_async(request)
            attempt_deadline = min(deadline, time.monotonic() + attempt_timeout)
            while rclpy.ok() and not future.done() and time.monotonic() < attempt_deadline:
                rclpy.spin_once(self, timeout_sec=0.05)
            if future.done() and future.result() is not None:
                if attempt > 1:
                    self.get_logger().info(f"{name} answered on attempt {attempt}")
                return future.result()
            if time.monotonic() >= deadline or not rclpy.ok():
                raise TimeoutError(f"Service timed out: {name} ({attempt} attempts)")
            self.get_logger().warn(
                f"No reply from {name} within {attempt_timeout:.0f} s; resending through a new client")
            self.destroy_client(clients.pop(name))

    def pose(self, index):
        xyz = self.data["positions"][index]
        pose = Pose()
        pose.position = Point(x=xyz[0], y=xyz[1], z=xyz[2])
        for axis, value in zip("xyzw", self.data["orientations_xyzw"][index]):
            setattr(pose.orientation, axis, value)
        return pose

    def corridor_constraints(self):
        return Constraints(name="bag_joint_corridor", joint_constraints=[
            JointConstraint(joint_name=name, position=middle,
                            tolerance_above=tolerance, tolerance_below=tolerance,
                            weight=1.0)
            for name, middle, tolerance in constraint_specs(self.corridor)
        ])

    def diagnose_start_ik_failure(self, request):
        """Classify an initial IK failure without sending any robot motion.

        The normal request combines the safety corridor and collision scene.
        Retrying the same pose with each condition removed independently tells
        the operator whether to adjust the corridor, a scene object, or the
        TCP pose itself.  These are read-only MoveIt service calls.
        """
        cases = (
            ("corridor_no_collision_check", True, False),
            ("unconstrained_collision_checked", False, True),
            ("unconstrained_no_collision_check", False, False),
        )
        diagnostics = {}
        for name, use_corridor, avoid_collisions in cases:
            probe = copy.deepcopy(request)
            probe.ik_request.constraints = (
                self.corridor_constraints() if use_corridor else Constraints())
            probe.ik_request.avoid_collisions = avoid_collisions
            reply = self.service(GetPositionIK, "/compute_ik", probe)
            entry = {"error_code": reply.error_code.val,
                     "uses_joint_corridor": use_corridor,
                     "collision_checked": avoid_collisions}
            if reply.error_code.val == 1:
                values = dict(zip(reply.solution.joint_state.name,
                                  reply.solution.joint_state.position))
                entry["joint_positions_rad"] = {
                    name: float(values[name]) for name in JOINTS if name in values
                }
            diagnostics[name] = entry
        self.report["start_ik_diagnostics"] = diagnostics
        compact = ", ".join(
            f"{name}={entry['error_code']}"
            for name, entry in diagnostics.items())
        self.get_logger().error(f"Start IK diagnostic: {compact}")
        return compact

    def publish_markers(self):
        if self.playback is not None:
            self.markers = self.build_markers()
        if self.markers is not None:
            self.marker_pub.publish(self.markers)

    def playback_position(self):
        """Return the current TCP point and progress for the active label."""
        state = self.playback
        rows = getattr(self, "reference_tcp_points", None)
        if state is None or not rows:
            return None
        first, last = state["start_sample"], state["end_sample"]
        if not 0 <= first <= last < len(rows):
            return None
        duration = float(state["duration_sec"])
        if duration <= 0.0:
            return None
        elapsed = duration if state["state"] != "running" else min(
            duration, max(0.0, time.monotonic() - state["started_monotonic"]))
        times = np.asarray([rows[index]["time_from_start_sec"]
                            for index in range(first, last + 1)], dtype=float)
        target_time = times[0] + elapsed
        upper = min(last, first + int(np.searchsorted(times, target_time, side="right")))
        lower = max(first, upper - 1)
        left_time, right_time = times[lower - first], times[upper - first]
        fraction = 0.0 if right_time <= left_time else (
            (target_time - left_time) / (right_time - left_time))
        fraction = min(1.0, max(0.0, float(fraction)))
        left = np.asarray([rows[lower][f"{axis}_m"] for axis in "xyz"], dtype=float)
        right = np.asarray([rows[upper][f"{axis}_m"] for axis in "xyz"], dtype=float)
        return {
            "position": (left * (1.0 - fraction) + right * fraction).tolist(),
            "end_sample": upper,
            "elapsed_sec": elapsed,
            "progress": elapsed / duration,
        }

    def build_markers(self):
        markers = []
        def marker(kind, color):
            m = Marker()
            m.header.frame_id = "base_link"
            m.ns, m.id, m.type, m.action = "fr5_path_preview", len(markers), kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = (*color, 1.0)
            markers.append(m)
            return m
        def point(v):
            return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))
        def text(position, label, color, height=0.015, size=0.012):
            m = marker(Marker.TEXT_VIEW_FACING, color)
            m.pose.position = point([position[0], position[1], position[2]+height])
            m.scale.z, m.text = size, label
        def arrow(origin, end, color):
            m = marker(Marker.ARROW, color)
            m.points = [point(origin), point(end)]
            m.scale.x, m.scale.y, m.scale.z = 0.002, 0.005, 0.008
        status = self.report["status"]
        color = (0.1, 0.9, 0.2) if status == "PLANNED" else (1.0, 0.6, 0.0)
        positions = self.data["positions"]
        # Delete the old marker set so a completed playback position does not
        # survive into the next preview on this transient-local topic.
        clear = Marker(action=Marker.DELETEALL)
        segments = self.data.get("path_segments", [])
        if segments:
            for segment in segments:
                first, last = segment["first_index"], segment["last_index"]
                route = positions[first:last + 1]
                segment_color = label_color(segment["label"])
                line = marker(Marker.LINE_STRIP, segment_color)
                line.scale.x, line.points = 0.003, [point(p) for p in route]
                midpoint = route[len(route) // 2]
                text(midpoint, f"LABEL {segment['label']}", segment_color,
                     height=0.022, size=0.014)
        else:
            line = marker(Marker.LINE_STRIP, color)
            line.scale.x, line.points = 0.002, [point(p) for p in positions]
        for p, label, c in ((positions[0], "START", (0.1, 1.0, 0.1)),
                            (positions[-1], "END", (1.0, 0.2, 0.2))):
            m = marker(Marker.SPHERE, c)
            m.pose.position = point(p)
            m.scale.x = m.scale.y = m.scale.z = 0.006
            text(p, label, c)
        if "process_start_index" in self.data:
            for index, label in ((self.data["process_start_index"], "CSV PROCESS START"),
                                 (self.data["process_end_index"], "CSV PROCESS END")):
                p = positions[index]
                m = marker(Marker.SPHERE, (1.0, 0.85, 0.0))
                m.pose.position = point(p)
                m.scale.x = m.scale.y = m.scale.z = 0.007
                text(p, label, (1.0, 0.85, 0.0))
        colors = [(1.0, 0.1, 0.1), (0.1, 1.0, 0.1), (0.1, 0.3, 1.0)]
        for origin, rotation, label, length in (
                ([0.0]*3, [[1,0,0],[0,1,0],[0,0,1]], "BASE", 0.08),
                (positions[self.data.get("process_start_index", 0)],
                 self.data["rotation_csv_to_base"], "CSV", 0.04)):
            for col, c in enumerate(colors):
                end = [origin[row]+length*rotation[row][col] for row in range(3)]
                arrow(origin, end, c)
                text(end, f"{label} +{'XYZ'[col]}", c)
        sample_indices = sorted(set([0, len(positions)-1] + list(range(0,len(positions),max(1,len(positions)//12)))))
        for i in sample_indices:
            end = [positions[i][j]+0.035*self.data["tool_axes_base"][i][j] for j in range(3)]
            arrow(positions[i], end, (1.0, 0.1, 1.0))
            if self.data["surface_normals_base"] is not None:
                outward = [-v for v in self.data["surface_normals_base"][i]]
                origin = self.data["unoffset_positions"][i]
                arrow(origin, [origin[j]+0.025*outward[j] for j in range(3)], (0.0, 0.9, 0.9))
        text(positions[len(positions)//2], f"{status} / PREVIEW ONLY", color)
        progress = self.playback_position()
        if progress is not None:
            state = self.playback
            completed = marker(Marker.LINE_STRIP, (1.0, 1.0, 0.05))
            completed.scale.x = 0.005
            completed.points = [
                point([row[f"{axis}_m"] for axis in "xyz"])
                for row in self.reference_tcp_points[
                    state["start_sample"]:progress["end_sample"] + 1]]
            completed.points.append(point(progress["position"]))
            current = marker(Marker.SPHERE, (1.0, 1.0, 0.05))
            current.pose.position = point(progress["position"])
            # Marker.SPHERE scale is its diameter in metres: 7 mm TCP cursor.
            current.scale.x = current.scale.y = current.scale.z = 0.007
            if state["state"] == "running":
                message = (f"CURRENT LABEL {state['label']}  {progress['progress'] * 100.0:.1f}%  "
                           f"{progress['elapsed_sec']:.1f} / {state['duration_sec']:.1f} s")
            elif state["next_label"] is not None:
                message = f"ARRIVED LABEL {state['label']}  |  ENTER -> LABEL {state['next_label']}"
            else:
                message = f"ARRIVED LABEL {state['label']}  |  COMPLETE"
            text(progress["position"], message, (1.0, 1.0, 0.05), height=0.032, size=0.018)
        return MarkerArray(markers=[clear]+markers)

    def make_markers(self):
        self.markers = self.build_markers()
        self.publish_markers()

    def save_report(self):
        self.report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        text = json.dumps(self.report, indent=2, allow_nan=False) + "\n"
        atomic_write(self.run_dir / "result.json", text)
        atomic_write(self.run_dir.parent / "latest.json", json.dumps({
            "status": self.report["status"], "result_file": str(self.run_dir / "result.json"),
            "preview_only": True}, indent=2) + "\n")
        if self.reference_files_ready and self.report["status"] == "PLANNED":
            reference_text = json.dumps(self.report, indent=2, allow_nan=False) + "\n"
            atomic_write(self.reference_run_dir / "result.json", reference_text)
            if self.reference_publish_latest:
                atomic_write(self.reference_root / "latest.json", json.dumps({
                    "status": "PLANNED", "result_file": str(self.reference_run_dir / "result.json"),
                    "reference_only": True}, indent=2) + "\n")
        self.status_pub.publish(String(data=text))

    def retime_joint_limits(self, dynamic_limits, names):
        """MoveIt (velocity, acceleration) limits, with velocity capped by tracking_joint_speed_rad_s."""
        cap = float(self.value("tracking_joint_speed_rad_s"))
        if not math.isfinite(cap) or cap < 0:
            raise RuntimeError("tracking_joint_speed_rad_s must be 0 (off) or positive")
        return [(min(dynamic_limits[name][0], cap) if cap > 0 else dynamic_limits[name][0],
                 dynamic_limits[name][1]) for name in names]

    def check_tool_model(self, xml):
        """Refuse to plan with a move_group started before the tool URDF (TCP) was changed."""
        tool = Path(get_package_share_directory("fairino5_v6_moveit2_config")) / "urdf/fr5_dispenser_tool.urdf"
        stale = stale_tool_joints(xml, tool.read_text())
        if stale:
            name, loaded, installed = stale[0]
            raise RuntimeError(
                f"move_group runs an older tool model than {tool.name} ({name}: loaded {loaded}, "
                f"installed {installed}); restart demo_gripper.launch.py and retry")

    def retained_stop_samples(self, stop_samples, retained, tcp_xyz):
        """Map {CSV row: planned sample} through redundant-sample removal; each must sit on its row."""
        retained = list(retained)
        mapped = {}
        for row, sample in stop_samples.items():
            index = bisect.bisect_left(retained, sample)
            candidates = [i for i in (index - 1, index) if 0 <= i < len(retained)]
            index = min(candidates, key=lambda i: abs(retained[i] - sample))
            mapped[row] = index
        error = max(float(np.linalg.norm(np.asarray(tcp_xyz[index]) - np.asarray(self.data["positions"][row])))
                    for row, index in mapped.items())
        self.report["stop_sample_csv_error_mm"] = error * 1000.0
        if error > 1e-5:
            raise RuntimeError(
                f"A planned start/end/retract stop is {error * 1000:.4f} mm from its CSV row")
        return mapped

    def move_knot_thinning(self, xml, trajectory, tcp_xyz, process_sample_indices):
        """(frames_of, tolerance m, orientation rad) for retime; (None, 0, inf) when disabled.

        The offline chain FK must reproduce MoveIt FK of every dense sample first.
        """
        tolerance_mm = float(self.value("move_knot_tolerance_mm"))
        orientation_deg = float(self.value("move_knot_orientation_tolerance_deg"))
        if (not math.isfinite(tolerance_mm) or tolerance_mm < 0
                or not math.isfinite(orientation_deg) or orientation_deg <= 0):
            raise RuntimeError("move_knot_tolerance_mm must be >= 0 and "
                               "move_knot_orientation_tolerance_deg > 0")
        if tolerance_mm == 0.0 or process_sample_indices is not None:
            return None, 0.0, math.inf
        chain = ChainFK(xml, "base_link", "fr5_tool_tcp", list(trajectory.joint_names))
        dense = chain.positions([point.positions for point in trajectory.points])
        error = float(np.max(np.linalg.norm(dense - np.asarray(tcp_xyz), axis=1)))
        if error > 1e-6:
            raise RuntimeError(
                f"Offline chain FK differs from MoveIt FK by {error * 1000:.4f} mm; "
                "set move_knot_tolerance_mm:=0.0")
        return chain.frames, tolerance_mm / 1000.0, math.radians(orientation_deg)

    def verify_tcp(self, state, index, label):
        request = GetPositionFK.Request(fk_link_names=["fr5_tool_tcp"], robot_state=state)
        request.header.frame_id = "base_link"
        response = self.service(GetPositionFK, "/compute_fk", request)
        if response.error_code.val != 1 or len(response.pose_stamped) != 1:
            raise RuntimeError(f"Could not verify {label} TCP by FK")
        pose = response.pose_stamped[0].pose
        xyz = [pose.position.x, pose.position.y, pose.position.z]
        q = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        if not all(math.isfinite(v) for v in xyz+q):
            raise RuntimeError(f"Non-finite {label} FK pose")
        error = math.dist(xyz, self.data["positions"][index])
        dot = abs(sum(a*b for a, b in zip(q, self.data["orientations_xyzw"][index])))
        angle_error = 2*math.acos(min(1.0, dot))
        if error > 0.0001 or angle_error > 0.001:
            raise RuntimeError(f"{label} TCP differs from the requested pose: {error}m, {angle_error}rad")
        self.report[f"{label}_fk_error_m"] = error
        self.report[f"{label}_fk_orientation_error_rad"] = angle_error

    def plan(self):
        # Seconds per planning stage, logged at the end (prepare = node start to here).
        stage_start = time.monotonic()
        timing = {"prepare": stage_start - self.created_at}
        def lap(name):
            nonlocal stage_start
            now = time.monotonic()
            timing[name], stage_start = now - stage_start, now
        limit_keys = ("has_velocity_limits", "max_velocity", "has_acceleration_limits", "max_acceleration")
        parameter_names = ["robot_description", "robot_description_semantic"] + [
            f"robot_description_planning.joint_limits.{joint}.{key}"
            for joint in JOINTS for key in limit_keys]
        reply = self.service(GetParameters, "/move_group/get_parameters",
                             GetParameters.Request(names=parameter_names))
        if len(reply.values) != len(parameter_names) or not all(v.string_value for v in reply.values[:2]):
            raise RuntimeError("MoveIt robot_description is missing")
        planning_parameters = dict(zip(parameter_names, reply.values))
        xml = reply.values[0].string_value
        self.report["kinematic_model_sha256"] = model_fingerprint(xml)
        self.report["semantic_model_sha256"] = semantic_fingerprint(reply.values[1].string_value)
        model = ET.fromstring(xml)
        self.check_tool_model(xml)
        model_links = {link.get("name") for link in model.findall("link")}
        required_tool_link = self.value("required_tool_link")
        if "fr5_tool_tcp" not in model_links or (
                required_tool_link and required_tool_link not in model_links):
            raise RuntimeError(
                f"MoveIt model must contain fr5_tool_tcp and {required_tool_link or 'the configured tool'}")
        limits, dynamic_limits = {}, {}
        for joint in model.findall("joint"):
            if joint.get("name") in JOINTS:
                limit = joint.find("limit")
                name = joint.get("name")
                limits[name] = (float(limit.get("lower")), float(limit.get("upper")))
                values = {key: planning_parameters[
                    f"robot_description_planning.joint_limits.{name}.{key}"] for key in limit_keys}
                if not values["has_velocity_limits"].bool_value or not values["has_acceleration_limits"].bool_value:
                    raise RuntimeError(f"MoveIt velocity/acceleration limits are required for {name}")
                dynamic_limits[name] = (
                    min(float(limit.get("velocity")), values["max_velocity"].double_value),
                    values["max_acceleration"].double_value)
        if set(limits) != set(JOINTS):
            raise RuntimeError("MoveIt model must contain j1..j6 with position limits")
        validate_against_robot_limits(self.corridor, limits)
        if any(not all(math.isfinite(v) and v > 0 for v in dynamic_limits[name]) for name in JOINTS):
            raise RuntimeError("Invalid MoveIt joint velocity/acceleration limits")
        self.report["robot_description_sha256"] = hashlib.sha256(xml.encode()).hexdigest()
        lap("parameters")
        scene = self.service(GetPlanningScene, "/get_planning_scene", GetPlanningScene.Request(
            components=PlanningSceneComponents(components=(PlanningSceneComponents.ROBOT_STATE |
                PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
                PlanningSceneComponents.WORLD_OBJECT_GEOMETRY))))
        self.report["world_object_ids"] = [obj.id for obj in scene.scene.world.collision_objects]
        for obj in scene.scene.world.collision_objects:
            if obj.id == "fr5_case":
                self.report["case_obstacle_sha256"] = case_geometry_sha256(obj)
        if self.value("require_case_obstacle") and "case_obstacle_sha256" not in self.report:
            raise RuntimeError(
                "Case obstacle fr5_case is not in the Planning Scene; run "
                "'ros2 launch fairino5_v6_moveit2_config case_obstacle.launch.py' and retry")
        lap("planning_scene")
        deadline = time.monotonic() + self.value("service_timeout_sec")
        while rclpy.ok() and not self.fresh_state() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not self.fresh_state():
            raise RuntimeError("Fresh joint feedback is required to seed IK")
        lap("joint_state")
        seed = copy.deepcopy(scene.scene.robot_state)
        seed.joint_state = copy.deepcopy(self.joint_state)
        seed.is_diff = False
        ik = GetPositionIK.Request()
        ik.ik_request.group_name = "fairino5_v6_group"
        ik.ik_request.ik_link_name = "fr5_tool_tcp"
        ik.ik_request.robot_state = seed
        ik.ik_request.constraints = self.corridor_constraints()
        ik.ik_request.avoid_collisions = True
        ik.ik_request.pose_stamped.header.frame_id = "base_link"
        ik.ik_request.pose_stamped.pose = self.pose(0)
        ik.ik_request.timeout.sec = 2
        start = self.service(GetPositionIK, "/compute_ik", ik)
        self.report["start_ik_error_code"] = start.error_code.val
        if start.error_code.val != 1:
            diagnostic = self.diagnose_start_ik_failure(ik)
            raise RuntimeError(
                f"CSV first TCP pose has no collision-free IK: code={start.error_code.val}; "
                f"{diagnostic}")
        start_values = dict(zip(start.solution.joint_state.name,
                                start.solution.joint_state.position))
        self.report["start_ik_joint_positions_rad"] = {
            name: start_values[name] for name in JOINTS
        }
        require_positions(self.corridor, start.solution.joint_state.name,
                          start.solution.joint_state.position, "start IK")
        start.solution.attached_collision_objects = seed.attached_collision_objects
        valid = self.service(GetStateValidity, "/check_state_validity", GetStateValidity.Request(
            robot_state=start.solution, group_name="fairino5_v6_group"))
        if not valid.valid:
            raise RuntimeError("Saved start IK state is invalid in the current scene")
        self.verify_tcp(start.solution, 0, "start_ik")
        lap("start_ik")
        # MoveIt time-parameterizes (and resamples) every Cartesian result, so CSV rows
        # inside one request are not kept as samples. Split the request at every
        # start/end/retract row: each piece then ends exactly on that row, which is
        # where execution stops and switches the dispenser.
        count = len(self.data["positions"])
        boundaries = sorted({index for index, row in enumerate(self.data.get("point_metadata", []))
                             if row.get("type") in ("start", "end", "retract") and index > 0}
                            | {count - 1})
        combined, stop_samples, piece_start = None, {}, 0
        state, time_offset = start.solution, 0.0
        for boundary in boundaries:
            request = GetCartesianPath.Request()
            request.header.frame_id = "base_link"
            request.start_state = state
            request.group_name, request.link_name = "fairino5_v6_group", "fr5_tool_tcp"
            request.waypoints = [self.pose(i) for i in range(piece_start + 1, boundary + 1)]
            request.max_step = self.value("max_step_m")
            request.revolute_jump_threshold = self.value("max_joint_step_rad")
            request.avoid_collisions = True
            request.path_constraints = self.corridor_constraints()
            request.max_velocity_scaling_factor = self.value("scale")
            request.max_acceleration_scaling_factor = self.value("scale")
            result = self.service(GetCartesianPath, "/compute_cartesian_path", request)
            if not math.isfinite(result.fraction):
                raise RuntimeError("MoveIt returned a non-finite path fraction")
            self.report.update(cartesian_fraction=result.fraction, cartesian_error_code=result.error_code.val)
            if result.error_code.val != 1 or result.fraction < 1.0-1e-6:
                done = piece_start + result.fraction * len(request.waypoints)
                self.report["cartesian_fraction"] = done / max(count - 1, 1)
                self.report["status"] = "INCOMPLETE"
                self.report["detail"] = "The entire CSV was not planned; no joint_preview file or dedicated full-path display was published."
                self.diagnose_partial_path(request, result, first_index=piece_start + 1)
                return
            piece = result.solution.joint_trajectory
            if not piece.points:
                raise RuntimeError("Invalid Cartesian joint trajectory")
            points = list(piece.points)
            if combined is None:
                combined = copy.deepcopy(piece)
                combined.points = []
            else:
                points = points[1:]  # equals the previous piece's last sample
            for point in points:
                point = copy.deepcopy(point)
                seconds = (point.time_from_start.sec + point.time_from_start.nanosec / 1e9
                           + time_offset)
                point.time_from_start.sec, point.time_from_start.nanosec = divmod(
                    round(seconds * 1e9), 10**9)
                combined.points.append(point)
            last = combined.points[-1]
            time_offset = last.time_from_start.sec + last.time_from_start.nanosec / 1e9
            stop_samples[boundary] = len(combined.points) - 1
            state = copy.deepcopy(start.solution)
            state.joint_state.name = list(piece.joint_names)
            state.joint_state.position = list(last.positions)
            state.joint_state.velocity, state.joint_state.effort = [], []
            piece_start = boundary
        self.report["cartesian_pieces"] = len(boundaries)
        lap("cartesian")
        result.solution.joint_trajectory = combined
        trajectory = result.solution.joint_trajectory
        names = list(trajectory.joint_names)
        if set(names) != set(JOINTS) or len(names) != 6 or not trajectory.points:
            raise RuntimeError("Invalid Cartesian joint trajectory")
        first_state = copy.deepcopy(start.solution)
        first_state.joint_state.name = names
        first_state.joint_state.position = list(trajectory.points[0].positions)
        first_state.joint_state.velocity, first_state.joint_state.effort = [], []
        if len(first_state.joint_state.position) != 6 or not all(
                math.isfinite(v) for v in first_state.joint_state.position):
            raise RuntimeError("Invalid first Cartesian joint sample")
        self.verify_tcp(first_state, 0, "trajectory_start")
        before = dict(zip(start.solution.joint_state.name, start.solution.joint_state.position))
        previous = [before[j] for j in names]
        max_jump, points = 0.0, []
        for sample in trajectory.points:
            values = list(sample.positions)
            if len(values) != 6 or not all(math.isfinite(v) for v in values):
                raise RuntimeError("Invalid joint samples in Cartesian trajectory")
            if any(not limits[j][0] <= v <= limits[j][1] for j, v in zip(names, values)):
                raise RuntimeError("Cartesian trajectory exceeds a joint position limit")
            require_positions(self.corridor, names, values, "Cartesian trajectory")
            jump = max(abs(a-b) for a, b in zip(values, previous))
            max_jump = max(max_jump, jump)
            if jump > self.value("max_joint_step_rad")+1e-9:
                raise RuntimeError("Cartesian trajectory contains an excessive joint step")
            points.append({"positions_rad": values, "time_from_start_sec":
                           sample.time_from_start.sec + sample.time_from_start.nanosec / 1e9})
            previous = values
        final_state = copy.deepcopy(start.solution)
        final_state.joint_state.name, final_state.joint_state.position = names, previous
        final_state.joint_state.velocity, final_state.joint_state.effort = [], []
        self.verify_tcp(final_state, -1, "final")
        self.verify_planned_tilt(xml, start.solution, names, points)
        lap("tilt_check")
        trajectory, tcp_xyz, retained = remove_redundant_tcp_samples(
            trajectory,
            [[row[f"{axis}_m"] for axis in "xyz"] for row in self.reference_tcp_points])
        self.report["redundant_tcp_samples_removed"] = len(self.reference_tcp_points) - len(retained)
        self.reference_tcp_points = [self.reference_tcp_points[index] for index in retained]
        stop_samples = self.retained_stop_samples(stop_samples, retained, tcp_xyz)
        process_sample_indices = None
        if "process_start_index" in self.data:
            work_start = np.asarray(self.data["process_positions"][0])
            work_end = np.asarray(self.data["process_positions"][-1])
            first, first_fraction, start_error = project_point_to_polyline(tcp_xyz, work_start)
            last, last_fraction, end_error = project_point_to_polyline(tcp_xyz, work_end)
            if first >= last or start_error > 0.0001 or end_error > 0.0001:
                raise RuntimeError(
                    f"Complete CSV process boundaries are absent from the planned TCP trajectory: "
                    f"indices {first}->{last}, errors {start_error*1000:.4f}/"
                    f"{end_error*1000:.4f} mm")
            process_sample_indices = (first, first_fraction, last, last_fraction)
        if self.data.get("path_format") == "aiglass_xyz_normals_v1":
            frames_of, tolerance_m, orientation_rad = self.move_knot_thinning(
                xml, trajectory, tcp_xyz, process_sample_indices)
            trajectory, speed_profile = retime_for_label_speeds(
                trajectory, tcp_xyz, self.data["positions"], self.data["point_metadata"],
                self.label_bundle["configs"], self.value("tcp_acceleration_mm_s2"),
                self.retime_joint_limits(dynamic_limits, trajectory.joint_names),
                frames_of=frames_of, move_tolerance_m=tolerance_m,
                move_orientation_tolerance_rad=orientation_rad, stop_samples=stop_samples)
            kept = speed_profile.pop("kept_dense_samples")
            tcp_xyz = tcp_xyz[kept]
            self.reference_tcp_points = [dict(self.reference_tcp_points[index], index=new)
                                         for new, index in enumerate(kept)]
            thinning = speed_profile["move_knot_thinning"]
            if thinning["enabled"]:
                self.get_logger().info(
                    f"Approach/retract knots thinned {thinning['dense_samples']} -> "
                    f"{thinning['kept_samples']}; spline TCP within "
                    f"{thinning['max_spline_deviation_mm']:.3f} mm / "
                    f"{thinning['max_spline_orientation_deviation_deg']:.3f} deg of the dense path")
        else:
            trajectory, speed_profile = retime_for_tcp_speed(
                trajectory, tcp_xyz,
                self.value("target_tcp_speed_mm_s"), self.value("tcp_acceleration_mm_s2"))
        speed_profile["planned_tcp_speed_tolerance_mm_s"] = self.value("planned_tcp_speed_tolerance_mm_s")
        if process_sample_indices is not None:
            first, first_fraction, last, last_fraction = process_sample_indices
            start_time = trajectory.points[first].time_from_start
            start_next = trajectory.points[first + 1].time_from_start
            end_time = trajectory.points[last].time_from_start
            end_next = trajectory.points[last + 1].time_from_start
            process_start = (start_time.sec + start_time.nanosec / 1e9) * (1 - first_fraction) + (
                start_next.sec + start_next.nanosec / 1e9) * first_fraction
            process_end = (end_time.sec + end_time.nanosec / 1e9) * (1 - last_fraction) + (
                end_next.sec + end_next.nanosec / 1e9) * last_fraction
            process_duration = process_end - process_start
            if (process_start < speed_profile["cruise_start_time_sec"] - 1e-6
                    or process_end > speed_profile["cruise_end_time_sec"] + 1e-6):
                raise RuntimeError("CSV process begins before TCP cruise speed or ends after deceleration starts")
            if process_duration > self.value("max_process_duration_sec"):
                raise RuntimeError(
                    f"CSV process duration {process_duration:.3f}s exceeds "
                    f"max_process_duration_sec={self.value('max_process_duration_sec'):.3f}s")
            speed_profile.update(process_start_time_sec=process_start,
                                 process_end_time_sec=process_end,
                                 process_duration_sec=process_duration,
                                 process_start_sample=first, process_end_sample=last,
                                 process_length_mm=self.data["process_length_m"] * 1000.0,
                                 lead_in_distance_mm=self.data["lead_in_distance_m"] * 1000.0,
                                 lead_out_distance_mm=self.data["lead_out_distance_m"] * 1000.0)
        result.solution.joint_trajectory = trajectory
        for point, row in zip(trajectory.points, self.reference_tcp_points):
            row["time_from_start_sec"] = point.time_from_start.sec + point.time_from_start.nanosec / 1e9
        points = [{"positions_rad": list(point.positions), "time_from_start_sec":
                   point.time_from_start.sec + point.time_from_start.nanosec / 1e9}
                  for point in trajectory.points]
        trajectory_times = np.asarray([point["time_from_start_sec"] for point in points])
        path_positions = np.asarray(self.data["positions"])
        def csv_context(sample_time):
            if "point_metadata" not in self.data:
                return ""
            trajectory_index = int(np.argmin(np.abs(trajectory_times - sample_time)))
            source_index = int(np.argmin(np.sum(
                (path_positions - tcp_xyz[trajectory_index]) ** 2, axis=1)))
            source = self.data["point_metadata"][source_index]
            return (f" (label={source['label']}, seq={source['seq']}, "
                    f"type={source['type']})")
        max_speed, max_acceleration = 0.0, 0.0
        for sample_time, _, velocity, acceleration in interpolation_samples(trajectory, 0.05, 0.02):
            for index, name in enumerate(names):
                speed_limit, acceleration_limit = dynamic_limits[name]
                if abs(velocity[index]) > speed_limit * 1.001:
                    raise RuntimeError(
                        f"TCP speed profile exceeds {name} velocity limit at {sample_time:.3f}s: "
                        f"{abs(velocity[index]):.6f} > {speed_limit:.6f} rad/s"
                        f"{csv_context(sample_time)}")
                if abs(acceleration[index]) > acceleration_limit * 1.001:
                    raise RuntimeError(
                        f"TCP speed profile exceeds {name} acceleration limit at {sample_time:.3f}s: "
                        f"{abs(acceleration[index]):.6f} > {acceleration_limit:.6f} rad/s²"
                        f"{csv_context(sample_time)}")
            max_speed = max(max_speed, float(np.max(np.abs(velocity))))
            max_acceleration = max(max_acceleration, float(np.max(np.abs(acceleration))))
        self.report.update(speed_profile=speed_profile,
                           retimed_max_joint_velocity_rad_s=max_speed,
                           retimed_max_joint_acceleration_rad_s2=max_acceleration)
        lap("retime")
        if speed_profile.get("mode") == "per_label":
            self.get_logger().info(
                f"Planned labels {self.label_bundle['selected_labels']} with per-phase speeds; "
                f"{speed_profile['duration_sec']:.1f}s total; "
                f"joint acceleration max {max_acceleration:.3f} rad/s²")
        else:
            self.get_logger().info(
                f"Planned TCP speed {speed_profile['target_tcp_speed_mm_s']:.3f} mm/s; "
                f"cruise {speed_profile['cruise_start_time_sec']:.1f}–"
                f"{speed_profile['cruise_end_time_sec']:.1f}s of "
                f"{speed_profile['duration_sec']:.1f}s total; "
                f"joint acceleration max {max_acceleration:.3f} rad/s²")
        if process_sample_indices is not None:
            self.get_logger().info(
                f"CSV process at constant speed: {speed_profile['process_duration_sec']:.2f}s; "
                f"tangent leads {speed_profile['lead_in_distance_mm']:.1f}/"
                f"{speed_profile['lead_out_distance_mm']:.1f} mm")
        self.report["route_order"] = [
            f"label_{label}" for label in self.label_bundle["selected_labels"]]
        self.report.update(status="PLANNED", trajectory_points=len(points), max_joint_step_rad=max_jump)
        atomic_write(self.run_dir / "joint_preview.json", json.dumps({
            "preview_only": True, "joint_names": names, "points": points}, indent=2, allow_nan=False)+"\n")
        payload = json.dumps(pack_trajectory(result.solution), indent=2, allow_nan=False)+"\n"
        atomic_write(self.run_dir / "execution_trajectory.json", payload)
        self.report["execution_trajectory_file"] = "execution_trajectory.json"
        self.report["execution_trajectory_sha256"] = digest(payload.encode())
        # A single ``id:=N`` is also a time-based simulation: it has no next
        # label to wait for, but it still needs the moving 7 mm TCP cursor.
        # ``id_real`` is a bundle-generation command, so do not delay its JSON
        # output by playing the visual simulation first.
        if (self.value("step_between_labels") and not self.value("exit_after_plan")
                and not self.value("id_real").strip()):
            self.play_label_trajectories(
                result.solution, start.solution, model.get("name", ""), speed_profile)
            self.get_logger().info(
                "선택한 모든 label 경로의 미리보기가 완료되었습니다.")
        else:
            self.display_pub.publish(DisplayTrajectory(
                model_id=model.get("name", ""), trajectory_start=start.solution,
                trajectory=[result.solution]))
        if should_publish_quaternion_csvs(self.label_bundle):
            self.report["quaternion_path_outputs"] = write_quaternion_csvs(
                self.data, self.label_bundle)
            self.get_logger().info(
                f"Quaternion CSV updated for labels {self.label_bundle['selected_labels']}: "
                f"{Path(self.label_bundle['root_dir']) / 'qun_path'}")
        if self.execution_bundle_requested:
            self.save_reference_bundle(
                trajectory, points, payload,
                publish_latest=(self.label_bundle["selector"] == "all"
                                and not self.value("id_real").strip()))
            bundle_result = self.reference_run_dir / "result.json"
            if self.reference_publish_latest:
                self.get_logger().info(
                    f"Full all-label execution bundle saved; fin_json latest.json will select: "
                    f"{bundle_result}")
            else:
                self.get_logger().info(
                    f"id_real execution bundle saved (not latest): {bundle_result}\n"
                    f"Run execute with preview_result:={bundle_result}")
        lap("outputs")
        self.report["preview_timing_sec"] = timing
        self.get_logger().info(
            "Preview timing (s): " + ", ".join(f"{name} {seconds:.2f}" for name, seconds in timing.items())
            + f"; total {sum(timing.values()):.2f}")

    def play_label_trajectories(self, robot_trajectory, initial_state, model_id, speed_profile):
        """Play one or more labels; only label transitions require Enter."""
        ranges = speed_profile.get("label_sample_ranges")
        if (not isinstance(ranges, list) or len(ranges) != len(self.label_bundle["selected_labels"])
                or (len(ranges) > 1 and self.step_terminal is None)):
            raise RuntimeError("Interactive label ranges or terminal are unavailable")
        full = robot_trajectory.joint_trajectory
        for range_index, item in enumerate(ranges):
            first, last = item["start_sample"], item["end_sample"]
            if not 0 <= first < last < len(full.points):
                raise RuntimeError(f"Invalid display samples for label {item['id']}")
            duration = float(item["duration_sec"])
            self.playback = {
                "state": "running", "label": item["id"],
                "next_label": (ranges[range_index + 1]["id"]
                               if range_index + 1 < len(ranges) else None),
                "start_sample": first, "end_sample": last,
                "duration_sec": duration, "started_monotonic": time.monotonic(),
            }
            # Publish before the DisplayTrajectory message so the bright sphere
            # starts exactly at the currently animated label's TCP start.
            self.make_markers()
            chunk = copy.deepcopy(robot_trajectory)
            chunk.joint_trajectory.points = [
                copy.deepcopy(point) for point in full.points[first:last + 1]]
            offset = (chunk.joint_trajectory.points[0].time_from_start.sec * 10**9
                      + chunk.joint_trajectory.points[0].time_from_start.nanosec)
            for point in chunk.joint_trajectory.points:
                stamp = point.time_from_start.sec * 10**9 + point.time_from_start.nanosec - offset
                point.time_from_start.sec, point.time_from_start.nanosec = divmod(stamp, 10**9)
            chunk_start = copy.deepcopy(initial_state)
            chunk_start.joint_state.name = list(full.joint_names)
            chunk_start.joint_state.position = list(chunk.joint_trajectory.points[0].positions)
            chunk_start.joint_state.velocity, chunk_start.joint_state.effort = [], []
            self.display_pub.publish(DisplayTrajectory(
                model_id=model_id, trajectory_start=chunk_start, trajectory=[chunk]))
            self.get_logger().info(
                f"Label {item['id']} simulation started; arrival in {duration:.2f}s")
            deadline = time.monotonic() + duration
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=min(0.1, deadline - time.monotonic()))
            self.playback["state"] = "arrived"
            self.make_markers()
            if range_index + 1 < len(ranges):
                next_label = ranges[range_index + 1]["id"]
                self.get_logger().info(
                    f"Label {item['id']} 도착. 다음 label {next_label}로 이동하려면 Enter를 누르세요.")
                if self.step_terminal.readline() == "":
                    raise RuntimeError("Terminal input closed while waiting for the next label")
            else:
                self.get_logger().info(
                    f"Label {item['id']} 도착. 선택 구간 미리보기가 완료되었습니다.")

    def diagnose_partial_path(self, request, result, first_index=1):
        """Explain a stopped plan. Diagnostic IK is never saved for execution."""
        trajectory = result.solution.joint_trajectory
        if not trajectory.points or not 0 <= result.fraction < 1:
            return
        index = min(len(self.data["positions"]) - 1,
                    first_index + int(result.fraction * len(request.waypoints)))
        diagnostic = {"next_waypoint_index_estimate": index,
                      "tested_position_base_mm": [v * 1000 for v in self.data["positions"][index]]}
        if "point_metadata" in self.data:
            source = self.data["point_metadata"][index]
            diagnostic.update(csv_seq=source["seq"], csv_label=source["label"],
                              csv_type=source["type"])
        self.report["partial_path_diagnostic"] = diagnostic
        for segment in self.data.get("path_segments", []):
            if segment["first_index"] <= index <= segment["last_index"]:
                diagnostic["csv_label"] = segment["label"]
                break
        try:
            state = copy.deepcopy(request.start_state)
            state.joint_state.name = list(trajectory.joint_names)
            state.joint_state.position = list(trajectory.points[-1].positions)
            state.joint_state.velocity, state.joint_state.effort = [], []
            ik = GetPositionIK.Request()
            ik.ik_request.robot_state = state
            ik.ik_request.group_name = request.group_name
            ik.ik_request.ik_link_name = request.link_name
            ik.ik_request.pose_stamped.header.frame_id = "base_link"
            ik.ik_request.pose_stamped.pose = self.pose(index)
            ik.ik_request.timeout.sec = 2
            def probe(name, constraints, avoid_collisions):
                request_copy = copy.deepcopy(ik)
                request_copy.ik_request.constraints = constraints
                request_copy.ik_request.avoid_collisions = avoid_collisions
                candidate = self.service(GetPositionIK, "/compute_ik", request_copy)
                entry = {"error_code": candidate.error_code.val,
                         "uses_joint_corridor": bool(constraints.joint_constraints),
                         "collision_checked": avoid_collisions}
                if candidate.error_code.val == 1:
                    values = dict(zip(candidate.solution.joint_state.name,
                                      candidate.solution.joint_state.position))
                    entry["joint_positions_rad"] = {
                        name: float(values[name]) for name in JOINTS if name in values}
                    if avoid_collisions:
                        validity = self.service(
                            GetStateValidity, "/check_state_validity",
                            GetStateValidity.Request(robot_state=candidate.solution,
                                                     group_name=request.group_name))
                        entry["state_valid"] = validity.valid
                diagnostic[name] = entry

            # These probes only query MoveIt.  They distinguish a corridor
            # boundary from an obstacle collision and from unreachable TCP
            # geometry at the exact waypoint where Cartesian planning stopped.
            probe("corridor_no_collision_check", copy.deepcopy(request.path_constraints), False)
            probe("unconstrained_collision_checked", Constraints(), True)
            probe("unconstrained_no_collision_check", Constraints(), False)
            self.get_logger().warn(f"Partial path diagnostic (no execution): {diagnostic}")
        except Exception as error:
            diagnostic["diagnostic_error"] = str(error)

    def save_reference_bundle(self, trajectory, points, payload, publish_latest):
        self.reference_run_dir.mkdir(parents=True, exist_ok=False)
        path_bytes = (self.run_dir / "path_base.csv").read_bytes()
        effective_bytes = (self.run_dir / "effective_parameters.yaml").read_bytes()
        atomic_write(self.reference_run_dir / "path_base.csv", path_bytes.decode())
        atomic_write(self.reference_run_dir / "effective_parameters.yaml", effective_bytes.decode())
        atomic_write(self.reference_run_dir / "execution_trajectory.json", payload)

        joint_text = io.StringIO()
        joint_fields = ["index", "time_from_start_sec"] + [f"{j}_position_rad" for j in trajectory.joint_names]
        joint_fields += [f"{j}_velocity_rad_s" for j in trajectory.joint_names]
        joint_fields += [f"{j}_acceleration_rad_s2" for j in trajectory.joint_names]
        writer = csv.DictWriter(joint_text, fieldnames=joint_fields)
        writer.writeheader()
        for index, sample in enumerate(trajectory.points):
            row = {"index": index, "time_from_start_sec":
                   sample.time_from_start.sec + sample.time_from_start.nanosec / 1e9}
            row.update({f"{j}_position_rad": v for j, v in zip(trajectory.joint_names, sample.positions)})
            row.update({f"{j}_velocity_rad_s": v for j, v in zip(trajectory.joint_names, sample.velocities)})
            row.update({f"{j}_acceleration_rad_s2": v for j, v in zip(trajectory.joint_names, sample.accelerations)})
            writer.writerow(row)
        joint_bytes = joint_text.getvalue().encode()
        atomic_write(self.reference_run_dir / "joint_reference.csv", joint_bytes.decode())

        tcp_text = io.StringIO()
        tcp_fields = ["index", "time_from_start_sec", "x_m", "y_m", "z_m",
                      "qx", "qy", "qz", "qw", "rx_deg", "ry_deg", "rz_deg"]
        writer = csv.DictWriter(tcp_text, fieldnames=tcp_fields)
        writer.writeheader()
        for row in self.reference_tcp_points:
            writer.writerow(row)
        tcp_bytes = tcp_text.getvalue().encode()
        atomic_write(self.reference_run_dir / "tcp_reference.csv", tcp_bytes.decode())
        self.report.update(
            reference_dir=str(self.reference_run_dir),
            reference_joint_file="joint_reference.csv", reference_joint_sha256=digest(joint_bytes),
            reference_tcp_file="tcp_reference.csv", reference_tcp_sha256=digest(tcp_bytes),
            reference_path_file="path_base.csv", reference_path_sha256=digest(path_bytes),
            reference_trajectory_file="execution_trajectory.json",
            reference_effective_parameters_file="effective_parameters.yaml")
        if "process_positions" in self.data:
            process_text = io.StringIO()
            process_writer = csv.writer(process_text)
            process_writer.writerow(["index", "base_x_m", "base_y_m", "base_z_m"])
            for index, position in enumerate(self.data["process_positions"]):
                process_writer.writerow([index, *position])
            process_bytes = process_text.getvalue().encode()
            atomic_write(self.reference_run_dir / "process_path_base.csv", process_bytes.decode())
            self.report.update(reference_process_path_file="process_path_base.csv",
                               reference_process_path_sha256=digest(process_bytes))
        self.reference_files_ready = True
        self.reference_publish_latest = bool(publish_latest)

    def verify_planned_tilt(self, xml, seed, names, points):
        """Tilt/normal check and TCP reference of every planned sample by offline chain FK.

        One /compute_fk per sample cost ~1.5 ms each (path1: ~3 s); MoveIt FK now re-checks
        the chain at both ends and every tilt_fk_check_stride-th sample instead.
        """
        normal_mode = self.value("orientation_mode") == "surface_normal"
        preferred = self.value("preferred_direction_base")
        norm = math.sqrt(sum(v*v for v in preferred))
        preferred = [v/norm for v in preferred]
        maximum, maximum_normal_deviation, tcp_rows = 0.0, 0.0, []
        label_metrics = {}
        if normal_mode:
            path_points = np.asarray(self.data["positions"])
            surface_normals = np.asarray(self.data["surface_normals_base"])
        chain = ChainFK(xml, "base_link", "fr5_tool_tcp", list(names))
        chain_xyz, rotations = chain.frames([sample["positions_rad"] for sample in points])
        chain_quat = rotation_quaternions(rotations)
        if not np.all(np.isfinite(chain_xyz)) or not np.all(np.isfinite(chain_quat)):
            raise RuntimeError("Non-finite TCP reference FK")
        stride = self.value("tilt_fk_check_stride")
        checked = sorted(set(range(0, len(points), stride)) | {len(points) - 1})
        position_error, angle_error = 0.0, 0.0
        for index in checked:
            state = copy.deepcopy(seed)
            state.joint_state.name, state.joint_state.position = names, points[index]["positions_rad"]
            state.joint_state.velocity, state.joint_state.effort = [], []
            request = GetPositionFK.Request(fk_link_names=["fr5_tool_tcp"], robot_state=state)
            request.header.frame_id = "base_link"
            response = self.service(GetPositionFK, "/compute_fk", request)
            if response.error_code.val != 1 or len(response.pose_stamped) != 1:
                raise RuntimeError("Could not compute TCP reference FK")
            pose = response.pose_stamped[0].pose
            xyz = [pose.position.x, pose.position.y, pose.position.z]
            quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
            if not all(math.isfinite(v) for v in xyz+quat):
                raise RuntimeError("Non-finite TCP reference FK")
            position_error = max(position_error, math.dist(xyz, chain_xyz[index]))
            angle_error = max(angle_error, 2*math.acos(min(1.0, abs(float(np.dot(quat, chain_quat[index]))))))
        if position_error > 1e-6 or angle_error > 1e-6:
            raise RuntimeError(
                f"Offline chain FK differs from MoveIt FK by {position_error * 1000:.4f} mm / "
                f"{math.degrees(angle_error):.6f} deg; check the URDF tool chain")
        self.report.update(tilt_fk_moveit_checked_samples=len(checked),
                           tilt_fk_max_position_error_m=position_error,
                           tilt_fk_max_orientation_error_rad=angle_error)
        chain_rpy = Rotation.from_quat(chain_quat).as_euler("xyz", degrees=True)
        for index, sample in enumerate(points):
            xyz = [float(v) for v in chain_xyz[index]]
            quat = [float(v) for v in chain_quat[index]]
            rpy = [float(v) for v in chain_rpy[index]]
            tcp_rows.append({"index": index, "time_from_start_sec": sample["time_from_start_sec"],
                             "x_m": xyz[0], "y_m": xyz[1], "z_m": xyz[2],
                             "qx": quat[0], "qy": quat[1], "qz": quat[2], "qw": quat[3],
                             "rx_deg": rpy[0], "ry_deg": rpy[1], "rz_deg": rpy[2]})
            if normal_mode:
                x, y, z, w = quat
                tool_z = [2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)]
                tilt = math.degrees(math.acos(max(-1.,min(1.,sum(a*b for a,b in zip(tool_z,preferred))))))
                maximum = max(maximum,tilt)
                nearest = int(np.argmin(np.sum((path_points-xyz)**2, axis=1)))
                deviation = math.degrees(math.acos(float(np.clip(
                    np.dot(tool_z, surface_normals[nearest]), -1., 1.))))
                maximum_normal_deviation = max(maximum_normal_deviation, deviation)
                if self.label_bundle is not None and "point_metadata" in self.data:
                    label = self.data["point_metadata"][nearest]["label"]
                    config = self.label_bundle["configs"][label]
                    metrics = label_metrics.setdefault(label, {"max_tilt_deg": 0.0,
                        "max_surface_normal_deviation_deg": 0.0})
                    metrics["max_tilt_deg"] = max(metrics["max_tilt_deg"], tilt)
                    metrics["max_surface_normal_deviation_deg"] = max(
                        metrics["max_surface_normal_deviation_deg"], deviation)
                    if tilt > config["max_tilt_deg"] + 1e-6:
                        raise RuntimeError(
                            f"Label {label} planned trajectory tilt {tilt:.4f} deg exceeds "
                            f"max_tilt_deg={config['max_tilt_deg']:.4f}")
                    if deviation > config["max_surface_normal_deviation_deg"] + 0.05:
                        raise RuntimeError(
                            f"Label {label} planned TCP axis differs from its surface normal by "
                            f"{deviation:.4f} deg; limit is "
                            f"{config['max_surface_normal_deviation_deg']:.4f} deg")
        self.reference_tcp_points = tcp_rows
        self.report["tcp_reference_samples_checked"] = len(tcp_rows)
        if normal_mode:
            self.report["planned_max_tilt_deg"] = maximum
            self.report["planned_max_surface_normal_deviation_deg"] = maximum_normal_deviation
            self.report["planned_tilt_samples_checked"] = len(points)
            self.report["planned_tilt_numerical_tolerance_deg"] = 1e-6
            if label_metrics:
                self.report["planned_orientation_metrics_by_label"] = label_metrics
            elif maximum > self.value("max_tilt_deg") + 1e-6:
                raise RuntimeError(f"Planned trajectory tilt {maximum:.4f} deg exceeds max_tilt_deg")
            if not label_metrics and maximum_normal_deviation > self.value("max_surface_normal_deviation_deg")+0.05:
                raise RuntimeError(
                    f"Planned TCP axis differs from the nearest CSV surface normal by "
                    f"{maximum_normal_deviation:.4f} deg; limit is "
                    f"{self.value('max_surface_normal_deviation_deg'):.4f} deg")

    def prepare(self):
        try:
            for name in ("max_step_m", "max_joint_step_rad", "scale", "service_timeout_sec", "service_attempt_sec",
                         "target_tcp_speed_mm_s", "tcp_acceleration_mm_s2",
                         "default_approach_speed_m_s", "default_retreat_speed_m_s",
                         "planned_tcp_speed_tolerance_mm_s", "lead_distance_factor",
                         "max_process_duration_sec"):
                if not math.isfinite(self.value(name)) or self.value(name) <= 0:
                    raise ValueError(f"{name} must be positive and finite")
            if not 0.0001 <= self.value("max_step_m") <= 0.05 or self.value("scale") > 1:
                raise ValueError("max_step_m must be 0.0001..0.05; scale must be (0,1]")
            if self.value("tilt_fk_check_stride") < 1:
                raise ValueError("tilt_fk_check_stride must be >= 1")
            self.corridor = parse_joint_corridor(
                {key: self.value(key) for key in CORRIDOR_KEYS})
            csv_path = Path(self.value("csv_file")).expanduser().absolute()
            label_root = self.value("label_path_dir")
            if not label_root:
                label_root = str(csv_path.parent.parent / csv_path.stem)
            requested_id_real = self.value("id_real").strip()
            selector = requested_id_real or self.value("id")
            self.label_bundle = load_label_configs(
                csv_path, selector, label_root, {
                    "work_speed_m_s": self.value("target_tcp_speed_mm_s") / 1000.0,
                    "approach_speed_m_s": self.value("default_approach_speed_m_s"),
                    "retreat_speed_m_s": self.value("default_retreat_speed_m_s"),
                    "target_max_tilt_deg": self.value("target_max_tilt_deg"),
                    "max_tilt_deg": self.value("max_tilt_deg"),
                    "max_surface_normal_deviation_deg":
                        self.value("max_surface_normal_deviation_deg"),
                })
            if self.label_bundle.get("skipped_labels"):
                self.get_logger().info(
                    f"Skipping labels {self.label_bundle['skipped_labels']} (skip: true in their "
                    f"label YAML); planning {self.label_bundle['selected_labels']}")
            if (not self.label_bundle["edit_mode"] and self.value("step_between_labels")
                    and self.value("check_moveit") and not self.value("exit_after_plan")):
                try:
                    tty_path = self.value("interactive_tty_path")
                    if not tty_path:
                        raise OSError("launch has no interactive terminal")
                    self.step_terminal = open(tty_path, "r", encoding="utf-8")
                except OSError as error:
                    raise ValueError(
                        "N-M/all interactive preview needs a terminal; use "
                        "step_between_labels:=false for non-interactive use") from error
            # Per-label tcp_z_mm is relative to the installed tool URDF, which plan() checks
            # against the model move_group runs (check_tool_model).
            tool_urdf = Path(get_package_share_directory(
                "fairino5_v6_moveit2_config")) / "urdf/fr5_dispenser_tool.urdf"
            tcp_z_reference_mm = tool_tcp_z_mm(tool_urdf.read_text())
            self.data = load_path(self.value("csv_file"), self.value("start_pose_file"),
                                  self.value("csv_x_axis"), self.value("csv_z_axis"),
                                  {key: self.value(key) for key in ORIENTATION_DEFAULTS},
                                  self.value("csv_coordinate_mode"),
                                  self.label_bundle["selected_labels"],
                                  self.label_bundle["configs"],
                                  self.value("csv_to_base_yaw_deg"), tcp_z_reference_mm)
            for segment in self.data.get("path_segments", []):
                if segment.get("tcp_z_mm") is not None:
                    self.get_logger().info(
                        f"Label {segment['label']}: tcp_z_mm {segment['tcp_z_mm']:g} "
                        f"(URDF {tcp_z_reference_mm:g}) -> targets moved "
                        f"{segment['tcp_shift_mm']:+.3f} mm against the tool axis")
                if segment.get("tcp_z_zones"):
                    low, high = segment["tcp_shift_range_mm"]
                    self.get_logger().info(
                        f"Label {segment['label']}: tcp_z_zones "
                        + ", ".join(f"s {z['s_from_mm']:g}-{z['s_to_mm']:g} mm nozzle lifted {z['lift_mm']:+g} mm"
                                    for z in segment["tcp_z_zones"])
                        + f" (targets moved {low:+.3f}..{high:+.3f} mm against the tool axis)")
            if self.value("use_lead_segments"):
                if self.data.get("path_format") == "aiglass_xyz_normals_v1":
                    raise ValueError("use_lead_segments is incompatible with per-label AIglass paths")
                self.data = extend_motion_path(
                    self.data, self.value("target_tcp_speed_mm_s"),
                    self.value("tcp_acceleration_mm_s2"), self.value("lead_distance_factor"))
            omitted = ("positions", "process_positions", "orientations_xyzw", "unoffset_positions",
                       "tool_axes_base", "surface_normals_base", "point_metadata")
            self.report.update({k: v for k, v in self.data.items() if k not in omitted})
            self.execution_bundle_requested = bool(
                requested_id_real or self.label_bundle["selector"] == "all")
            self.report.update(
                id=self.label_bundle["selector"],
                id_real=(requested_id_real or None),
                execution_bundle_requested=self.execution_bundle_requested,
                selection_mode=("id_real_execution_bundle" if requested_id_real
                                else ("single_edit" if self.label_bundle["edit_mode"]
                                else ("all_publish_after_complete_preview"
                                      if self.label_bundle["selector"] == "all"
                                      else "multi_check_only"))),
                label_path_dir=self.label_bundle["root_dir"],
                skipped_labels=self.label_bundle.get("skipped_labels", []),
                label_config_files=self.label_bundle["records"],
                label_config_files_created=self.label_bundle["created_files"])
            self.report["effective_parameters"] = {
                key: self.value(key) for key in ["id", "id_real", "csv_file", "start_pose_file", "label_path_dir",
                    "output_dir", "reference_dir", "csv_x_axis", "csv_z_axis", "csv_to_base_yaw_deg",
                    "csv_coordinate_mode", "required_tool_link",
                    "check_moveit", "step_between_labels", "max_step_m", "max_joint_step_rad",
                    "scale", "target_tcp_speed_mm_s",
                    "default_approach_speed_m_s", "default_retreat_speed_m_s",
                    "tcp_acceleration_mm_s2", "planned_tcp_speed_tolerance_mm_s",
                    "tracking_joint_speed_rad_s", "move_knot_tolerance_mm",
                    "move_knot_orientation_tolerance_deg", "tilt_fk_check_stride", "require_case_obstacle", "use_lead_segments", "lead_distance_factor", "max_process_duration_sec",
                    "service_timeout_sec", "use_sim_time", *CORRIDOR_KEYS,
                    *ORIENTATION_DEFAULTS]}
            self.report["settings_file"] = self.value("settings_file")
            if self.value("settings_file"):
                self.report["settings_file_sha256"] = digest(Path(self.value("settings_file")).read_bytes())
            atomic_write(self.run_dir / "effective_parameters.yaml", yaml.safe_dump(
                {"preview_path": {"ros__parameters": self.report["effective_parameters"]}}, sort_keys=False))
            self.report["effective_parameters_sha256"] = digest((self.run_dir / "effective_parameters.yaml").read_bytes())
            start_source = ("csv_absolute_base_link" if self.value("csv_coordinate_mode") == "base_link_absolute"
                            else "saved_tcp_pose_plus_configured_offset")
            self.report.update(path_start_source=start_source, point_count=len(self.data["positions"]),
                               start_position_m=self.data["positions"][0], end_position_m=self.data["positions"][-1],
                               max_step_m=self.value("max_step_m"), joint_step_limit_rad=self.value("max_joint_step_rad"),
                               joint_corridor=self.corridor,
                               velocity_acceleration_scale=self.value("scale"), status="GEOMETRY_ONLY")
            text = io.StringIO()
            writer = csv.writer(text)
            writer.writerow(["index", "base_x_m", "base_y_m", "base_z_m", "qx", "qy", "qz", "qw",
                             "original_base_x_m", "original_base_y_m", "original_base_z_m"])
            for i, p in enumerate(self.data["positions"]):
                writer.writerow([i, *p, *self.data["orientations_xyzw"][i], *self.data["unoffset_positions"][i]])
            atomic_write(self.run_dir / "path_base.csv", text.getvalue())
            self.get_logger().info(
                f"Path start source={start_source}: "
                f"base_link xyz(m)={self.data['positions'][0]}, "
                f"first quaternion(x,y,z,w)={self.data['orientations_xyzw'][0]}; "
                f"path offset={self.value('path_offset_m')} m")
            self.make_markers()
            self.save_report()
            self.get_logger().info(f"Preview: {len(self.data['positions'])} points, {self.data['length_m']:.6f} m; orientation={self.value('orientation_mode')}")
            if self.value("check_moveit"):
                self.report["status"] = "PLANNING"
                self.save_report()
                self.make_markers()
                self.plan()
        except Exception as error:
            self.report.update(status="FAILED", detail=str(error))
            self.get_logger().error(f"Preview check failed: {error}")
        self.save_report()
        if self.data is None:
            return False
        self.make_markers()
        self.get_logger().info(f"{self.report['status']}: {self.run_dir / 'result.json'}; no execution requested")
        if self.report["status"] == "INCOMPLETE":
            self.get_logger().warn(f"Only {self.report['cartesian_fraction']*100:.2f}% of the path was planned")
        return self.report["status"] != "FAILED"


def main(args=None):
    if not rclpy.ok():
        os.environ["ROS_DOMAIN_ID"] = "119"
        rclpy.init(args=args)
    node = None
    result = 0
    try:
        node = PreviewPath()
        discovery_node = globals().pop("DISCOVERY_NODE", None)
        if discovery_node is not None:
            discovery_node.destroy_node()
        if node.prepare():
            if node.value("exit_after_plan"):
                result = 0 if node.report["status"] in ("PLANNED", "GEOMETRY_ONLY") else 1
            else:
                rclpy.spin(node)
        else:
            result = 1
    except KeyboardInterrupt:
        pass
    except Exception as error:
        if node is not None:
            node.get_logger().error(str(error))
        else:
            print(str(error), flush=True)
        result = 1
    finally:
        if node is not None:
            if node.step_terminal is not None:
                node.step_terminal.close()
            try:
                node.destroy_node()
            except KeyboardInterrupt:
                pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except KeyboardInterrupt:
                pass
    return result


if __name__ == "__main__":
    raise SystemExit(main())
