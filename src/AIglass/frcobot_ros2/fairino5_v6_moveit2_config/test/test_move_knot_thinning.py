"""No hardware: offline chain FK and approach/retract knot thinning in the per-label retime."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
PACKAGE_TOOL = Path(__file__).resolve().parents[1] / "urdf/fr5_dispenser_tool.urdf"
from chain_fk import ChainFK, rotation_quaternions
from scipy.spatial.transform import Rotation
from path_trajectory import (dispense_windows, reduce_move_knots, retime_for_label_speeds,
                             rotation_angle, spline_limit_scale, stale_tool_joints)

TWO_LINK = """<robot name="t">
  <link name="base_link"/><link name="a"/><link name="b"/><link name="tip"/>
  <joint name="j1" type="revolute"><parent link="base_link"/><child link="a"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="j2" type="revolute"><parent link="a"/><child link="b"/>
    <origin xyz="0.2 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>
  <joint name="tool" type="fixed"><parent link="b"/><child link="tip"/>
    <origin xyz="0.1 0 0" rpy="0 1.5707963 0"/></joint>
</robot>"""


def frames_of(rows):
    """Synthetic robot: TCP xyz = 0.1 * (j1, j2, j3), tool yaw = j6; j4/j5 do not move the TCP."""
    rows = np.atleast_2d(np.asarray(rows, dtype=float))
    yaw = rows[:, 5]
    rotation = np.zeros((len(rows), 3, 3))
    rotation[:, 0, 0], rotation[:, 0, 1] = np.cos(yaw), -np.sin(yaw)
    rotation[:, 1, 0], rotation[:, 1, 1] = np.sin(yaw), np.cos(yaw)
    rotation[:, 2, 2] = 1.0
    return rows[:, :3] * 0.1, rotation


def jittery_label():
    """approach 20 mm down, 10 mm stroke at 0.1 mm, retract 20 mm up; j4 jitters (IK noise)."""
    rng = np.random.default_rng(3)
    xyz, kinds = [], []
    for i in range(201):
        xyz.append([0.0, 0.0, 0.02 - i * 0.0001]); kinds.append("approach")
    kinds[-1] = "start"
    for i in range(1, 101):
        xyz.append([i * 0.0001, 0.0, 0.0]); kinds.append("path")
    kinds[-1] = "end"
    for i in range(1, 201):
        xyz.append([0.01, 0.0, i * 0.0001]); kinds.append("retract")
    xyz = np.asarray(xyz)
    trajectory = JointTrajectory(joint_names=[f"j{i}" for i in range(1, 7)])
    for index, point in enumerate(xyz):
        jitter = 0.0 if kinds[index] in ("path", "start", "end") else rng.normal(0.0, 0.002)
        trajectory.points.append(JointTrajectoryPoint(
            positions=[*(point * 10.0), 0.3 + jitter, 0.0, 0.0]))
    # Sparse CSV rows like the AIglass source: approach, start, path..., end, retract.
    rows = [0, 200] + list(range(210, 300, 10)) + [300, 500]
    source = xyz[rows]
    metadata = [{"label": 1, "type": kinds[0]}, {"label": 1, "type": "start"}]
    metadata += [{"label": 1, "type": "path"} for _ in range(9)]
    metadata += [{"label": 1, "type": "end"}, {"label": 1, "type": "retract"}]
    return trajectory, xyz, source, metadata


class ChainFKTest(unittest.TestCase):
    def test_two_link_planar_chain(self):
        chain = ChainFK(TWO_LINK, "base_link", "tip", ["j1", "j2"])
        q = np.array([[0.0, 0.0], [math.pi / 2, 0.0], [0.3, -0.7]])
        position, rotation = chain.frames(q)
        expected = np.array([[0.2 * math.cos(a) + 0.1 * math.cos(a + b),
                              0.2 * math.sin(a) + 0.1 * math.sin(a + b), 0.1] for a, b in q])
        np.testing.assert_allclose(position, expected, atol=1e-12)
        # The fixed tool frame pitches +90 deg: its z axis is the link's x direction.
        np.testing.assert_allclose(rotation[2][:, 2], [math.cos(-0.4), math.sin(-0.4), 0.0], atol=1e-6)

    def test_missing_chain_is_rejected(self):
        with self.assertRaises(ValueError):
            ChainFK(TWO_LINK, "base_link", "nowhere", ["j1", "j2"])

    def test_quaternions_follow_eigen_sign_rule(self):
        # Every branch of Eigen's matrix->quaternion (trace > 0, then the largest diagonal).
        rotations = Rotation.from_euler("xyz", [[0.1, -0.2, 0.3], [math.pi, 0, 0], [0, math.pi, 0],
                                                [0, 0, math.pi], [2.5, -1.0, 2.0]]).as_matrix()
        quaternions = rotation_quaternions(rotations)
        np.testing.assert_allclose(np.linalg.norm(quaternions, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(quaternions).as_matrix(), rotations, atol=1e-12)
        self.assertGreater(quaternions[0, 3], 0)            # trace > 0: w positive
        self.assertAlmostEqual(quaternions[1, 0], 1.0)      # 180 deg about x: x positive
        self.assertAlmostEqual(quaternions[2, 1], 1.0)
        self.assertAlmostEqual(quaternions[3, 2], 1.0)


class ToolModelTest(unittest.TestCase):
    def test_changed_tcp_origin_is_reported(self):
        tool = PACKAGE_TOOL.read_text()
        self.assertEqual(stale_tool_joints(tool, tool), [])
        old = tool.replace('name="nozzle_mount_to_tcp"', 'name="nozzle_mount_to_tcp_x"')
        self.assertEqual([item[0] for item in stale_tool_joints(old, tool)], ["nozzle_mount_to_tcp"])
        import re
        moved = re.sub(r'(name="nozzle_mount_to_tcp".*?<origin xyz=")([^"]*)"', r'\g<1>0 0 0.123"',
                       tool, flags=re.S)
        (name, loaded, installed), = stale_tool_joints(moved, tool)
        self.assertEqual(name, "nozzle_mount_to_tcp")
        self.assertAlmostEqual(loaded[2], 0.123)


class MoveKnotThinningTest(unittest.TestCase):
    def test_straight_move_keeps_only_protected_and_work_knots(self):
        positions = np.zeros((11, 6))
        positions[:, 0] = np.linspace(0.0, 1.0, 11)
        move = np.array([True] * 4 + [False] * 2 + [True] * 4)
        kept = reduce_move_knots(positions, {0, 10}, move, frames_of, 1e-6)
        self.assertEqual(kept, [0, 4, 5, 6, 10])

    def test_curved_move_respects_tolerance_and_protected_stops(self):
        u = np.linspace(0.0, 1.0, 101)
        positions = np.zeros((101, 6))
        positions[:, 0], positions[:, 1] = np.cos(u), np.sin(u)
        kept = reduce_move_knots(positions, {50}, np.ones(100, dtype=bool), frames_of, 1e-5)
        self.assertIn(50, kept)
        self.assertLess(len(kept), 60)
        dense = frames_of(positions)[0]
        for first, last in zip(kept[:-1], kept[1:]):
            share = (np.arange(first, last + 1) - first)[:, None] / max(last - first, 1)
            chord = positions[first] + share * (positions[last] - positions[first])
            error = np.linalg.norm(frames_of(chord)[0] - dense[first:last + 1], axis=1)
            self.assertLessEqual(float(error.max()), 1e-5 + 1e-12)

    def test_orientation_tolerance_keeps_knots_where_the_tool_turns(self):
        positions = np.zeros((101, 6))
        positions[:, 0] = np.linspace(0.0, 1.0, 101)
        positions[:, 5] = 0.2 * np.sin(np.linspace(0.0, math.pi, 101))
        loose = reduce_move_knots(positions, set(), np.ones(100, dtype=bool), frames_of, 1e-3)
        tight = reduce_move_knots(positions, set(), np.ones(100, dtype=bool), frames_of, 1e-3,
                                  math.radians(0.1))
        self.assertEqual(loose, [0, 100])
        self.assertGreater(len(tight), 5)
        dense_rotation = frames_of(positions)[1]
        for first, last in zip(tight[:-1], tight[1:]):
            share = (np.arange(first, last + 1) - first)[:, None] / max(last - first, 1)
            chord = positions[first] + share * (positions[last] - positions[first])
            angle = rotation_angle(frames_of(chord)[1], dense_rotation[first:last + 1])
            self.assertLessEqual(float(angle.max()), math.radians(0.1) + 1e-12)

    def test_retime_thins_moves_but_keeps_every_stroke_sample(self):
        trajectory, xyz, source, metadata = jittery_label()
        configs = {1: {"work_speed_m_s": 0.005, "approach_speed_m_s": 0.02, "retreat_speed_m_s": 0.02}}
        limits = [(0.6, 1.4)] * 6
        dense, dense_profile = retime_for_label_speeds(
            trajectory, xyz, source, metadata, configs, 100.0, limits)
        thin, profile = retime_for_label_speeds(
            trajectory, xyz, source, metadata, configs, 100.0, limits,
            frames_of=frames_of, move_tolerance_m=0.0001,
            move_orientation_tolerance_rad=math.radians(0.2))
        kept = profile["kept_dense_samples"]
        info = profile["move_knot_thinning"]
        self.assertTrue(info["enabled"])
        self.assertEqual(info["kept_samples"], len(thin.points))
        self.assertLess(len(kept), len(xyz) // 2)
        self.assertLessEqual(info["max_spline_deviation_mm"], 0.1)
        self.assertEqual(dense_profile["kept_dense_samples"], list(range(len(xyz))))
        self.assertFalse(dense_profile["move_knot_thinning"]["enabled"])
        # Every stroke sample survives and the windows land on the same dense samples.
        (window,) = profile["dispense_windows"]
        (dense_window,) = dense_profile["dispense_windows"]
        on, off = window["on_sample"], window["off_sample"]
        self.assertEqual(kept[on:off + 1], list(range(dense_window["on_sample"],
                                                      dense_window["off_sample"] + 1)))
        self.assertEqual(kept[window["retract_sample"]], dense_window["retract_sample"])
        for key in ("on_sample", "off_sample", "retract_sample"):
            self.assertIn(window[key], profile["stop_samples"])
            self.assertTrue(all(v == 0.0 for v in thin.points[window[key]].velocities))
        # The stroke keeps its timing; the jittery moves get much faster.
        stroke = window["off_time_sec"] - window["on_time_sec"]
        dense_stroke = dense_window["off_time_sec"] - dense_window["on_time_sec"]
        self.assertAlmostEqual(stroke, dense_stroke, places=6)
        self.assertLess(profile["duration_sec"] - stroke,
                        0.7 * (dense_profile["duration_sec"] - dense_stroke))
        t = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in thin.points])
        q = np.array([p.positions for p in thin.points])
        scale, _ = spline_limit_scale(q, t, profile["stop_samples"], limits, 1.0)
        self.assertLessEqual(float(scale.max()), 1.0)

    def test_exact_stop_samples_fix_windows_and_piece_speed_caps(self):
        # The planned approach bulges 2 mm sideways, so the planned path is longer than the
        # CSV and arc-length fractions put the stops off the CSV start/end rows.
        trajectory, xyz, source, metadata = jittery_label()
        xyz = xyz.copy()
        bulge = np.sin(np.linspace(0.0, np.pi, 201)) * 0.002
        xyz[:201, 1] += bulge
        configs = {1: {"work_speed_m_s": 0.005, "approach_speed_m_s": 0.02, "retreat_speed_m_s": 0.02}}
        rows = [0, 200] + list(range(210, 300, 10)) + [300, 500]
        stop_samples = {1: 200, 11: 300, 12: 500}  # source rows start, end, retract
        guessed = dispense_windows(xyz, source, metadata)[0]
        self.assertNotEqual(guessed["on_sample"], 200)
        result, profile = retime_for_label_speeds(
            trajectory, xyz, source, metadata, configs, 100.0, [(0.6, 1.4)] * 6,
            stop_samples=stop_samples)
        (window,) = profile["dispense_windows"]
        self.assertEqual((window["on_sample"], window["off_sample"], window["retract_sample"]),
                         (200, 300, 500))
        t = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in result.points])
        speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(t) * 1000.0
        self.assertLessEqual(float(speed[200:300].max()), 5.0 + 1e-6)  # stroke: work cap only

    def test_speed_zone_slows_only_its_part_of_the_stroke(self):
        trajectory, xyz, source, metadata = jittery_label()
        configs = {1: {"work_speed_m_s": 0.004, "approach_speed_m_s": 0.02, "retreat_speed_m_s": 0.02,
                       "speed_zones": [{"s_from_mm": 4.0, "s_to_mm": 6.0, "speed_m_s": 0.001}]}}
        stop_samples = {1: 200, 11: 300, 12: 500}
        result, profile = retime_for_label_speeds(
            trajectory, xyz, source, metadata, configs, 100.0, [(3.0, 5.0)] * 6, stop_samples=stop_samples)
        t = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in result.points])
        speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(t) * 1000.0
        s_mid = (np.arange(200, 300) - 200 + 0.5) * 0.1   # stroke samples are 0.1 mm apart
        stroke = speed[200:300]
        self.assertLessEqual(float(stroke[(s_mid >= 4.0) & (s_mid <= 6.0)].max()), 1.0 + 1e-6)
        self.assertGreater(float(stroke[(s_mid > 1.0) & (s_mid < 3.0)].max()), 3.0)   # back to 4 mm/s
        self.assertGreater(float(stroke[(s_mid > 7.0) & (s_mid < 9.0)].max()), 3.0)
        (zone,) = profile["speed_zones_applied"]
        self.assertEqual((zone["label"], zone["segments"]), (1, 20))

    def test_thinning_needs_joint_limits(self):
        trajectory, xyz, source, metadata = jittery_label()
        configs = {1: {"work_speed_m_s": 0.005, "approach_speed_m_s": 0.02, "retreat_speed_m_s": 0.02}}
        with self.assertRaises(ValueError):
            retime_for_label_speeds(trajectory, xyz, source, metadata, configs, 100.0,
                                    frames_of=frames_of, move_tolerance_m=0.0001)


if __name__ == "__main__":
    unittest.main()
