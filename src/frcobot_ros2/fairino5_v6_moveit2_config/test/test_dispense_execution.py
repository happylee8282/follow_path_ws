"""No hardware: dispenser windows, stop-to-stop segments and ON/OFF sequencing."""
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import execute_path
from execute_path import ExecutePath
import numpy as np
from path_trajectory import (dispense_windows, joint_limited_durations, retime_for_label_speeds,
                             spline_limit_scale, stretch_for_joint_limits)

KINDS = ["approach", "start", "path", "path", "end", "retract"]


def two_label_path():
    xyz, metadata = [], []
    for label in (3, 4):
        for kind in KINDS:
            xyz.append([len(xyz) * 0.001, 0.0, 0.0])
            metadata.append({"label": label, "type": kind,
                             "dispense": int(kind in ("start", "path", "end"))})
    return xyz, metadata


def ready(value):
    future = Future()
    future.set_result(value)
    return future


class Logger:
    def info(self, *_args): pass
    def warn(self, *_args): pass


class DispenseWindowTests(unittest.TestCase):
    def test_windows_follow_each_labels_start_and_end_rows(self):
        xyz, metadata = two_label_path()
        self.assertEqual(dispense_windows(xyz, xyz, metadata), [
            {"id": 3, "on_sample": 1, "off_sample": 4, "retract_sample": 5},
            {"id": 4, "on_sample": 7, "off_sample": 10, "retract_sample": 11}])

    def test_coarse_samples_that_merge_stops_are_rejected(self):
        xyz, metadata = two_label_path()
        planned = [xyz[0], xyz[5], xyz[11]]
        with self.assertRaisesRegex(ValueError, "overlap"):
            dispense_windows(planned, xyz, metadata)

    def test_label_without_end_row_is_rejected(self):
        xyz, metadata = two_label_path()
        metadata[4]["type"] = "path"
        with self.assertRaisesRegex(ValueError, "one start row before one end row"):
            dispense_windows(xyz, xyz, metadata)

    def test_retiming_publishes_windows_on_zero_velocity_stops(self):
        xyz, metadata = two_label_path()
        trajectory = JointTrajectory(joint_names=[f"j{i}" for i in range(1, 7)])
        for point in xyz:
            trajectory.points.append(JointTrajectoryPoint(
                positions=[point[0] * (joint + 1) for joint in range(6)]))
        configs = {label: {"work_speed_m_s": 0.0033, "approach_speed_m_s": 0.1,
                           "retreat_speed_m_s": 0.08} for label in (3, 4)}
        result, profile = retime_for_label_speeds(trajectory, xyz, xyz, metadata, configs, 20.0)
        windows = profile["dispense_windows"]
        self.assertEqual([(w["id"], w["on_sample"], w["off_sample"]) for w in windows],
                         [(3, 1, 4), (4, 7, 10)])
        self.assertEqual([w["retract_sample"] for w in windows], [5, 11])
        for window in windows:
            for key in ("on", "off", "retract"):
                point = result.points[window[f"{key}_sample"]]
                self.assertEqual(list(point.velocities), [0.0] * 6)
                self.assertAlmostEqual(window[f"{key}_time_sec"],
                                       point.time_from_start.sec + point.time_from_start.nanosec / 1e9)


class JointLimitRetimeTests(unittest.TestCase):
    @staticmethod
    def cubic_peaks(trajectory):
        t = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in trajectory.points])
        q = np.array([p.positions for p in trajectory.points]); v = np.array([p.velocities for p in trajectory.points])
        dt = np.diff(t)[:, None]; dq = np.diff(q, axis=0)
        a0 = (6 * dq - (4 * v[:-1] + 2 * v[1:]) * dt) / dt ** 2
        a1 = (-6 * dq + (2 * v[:-1] + 4 * v[1:]) * dt) / dt ** 2
        return float(np.max(np.maximum(np.abs(a0), np.abs(a1))))

    def test_reorientation_at_a_stop_is_slowed_to_joint_limits(self):
        xyz, metadata = two_label_path()
        trajectory = JointTrajectory(joint_names=[f"j{i}" for i in range(1, 7)])
        for index, point in enumerate(xyz):
            # Label 3 end -> retract (samples 4 -> 5) turns the wrist 0.5 rad over 1 mm of TCP travel.
            wrist = 0.5 if index >= 5 else 0.0
            trajectory.points.append(JointTrajectoryPoint(
                positions=[point[0], 0.0, 0.0, 0.0, 0.0, wrist]))
        configs = {label: {"work_speed_m_s": 0.0033, "approach_speed_m_s": 0.02,
                           "retreat_speed_m_s": 0.02} for label in (3, 4)}
        unlimited, _ = retime_for_label_speeds(trajectory, xyz, xyz, metadata, configs, 20.0)
        limited, profile = retime_for_label_speeds(trajectory, xyz, xyz, metadata, configs, 20.0,
                                                   [(3.15, 0.7)] * 6)
        self.assertGreater(self.cubic_peaks(unlimited), 0.7)
        self.assertLessEqual(self.cubic_peaks(limited), 0.7)
        self.assertGreater(profile["joint_limited_segments"], 0)
        for window in profile["dispense_windows"]:
            self.assertEqual(list(limited.points[window["retract_sample"]].velocities), [0.0] * 6)

    def test_joint_profile_approaches_bang_bang_time(self):
        # 0.5 rad on one joint split into 50 samples, at rest at both ends.
        positions = np.zeros((51, 6)); positions[:, 3] = np.linspace(0.0, 0.5, 51)
        durations = joint_limited_durations(positions, {0, 50}, [(3.15, 0.7)] * 6, margin=1.0)
        self.assertAlmostEqual(float(np.sum(durations)), 2 * np.sqrt(0.5 / 0.7), delta=0.05)
        stretched, _, _ = stretch_for_joint_limits(positions, np.r_[0.0, np.cumsum(durations)],
                                                   {0, 50}, [(3.15, 0.7)] * 6)
        self.assertLess(stretched[-1], 3 * 2 * np.sqrt(0.5 / 0.7))

    def test_stroke_slows_only_where_the_wrist_turns(self):
        # One label: approach, start, 200 x 0.1 mm stroke, end, retract. The wrist (j6)
        # turns 0.3 rad over the middle 2 mm of the stroke only.
        kinds = ["approach", "start"] + ["path"] * 199 + ["end", "retract"]
        xyz = [[0.0, 0.0, 0.01]] + [[i * 0.0001, 0.0, 0.0] for i in range(201)] + [[0.02, 0.0, 0.01]]
        metadata = [{"label": 1, "type": kind} for kind in kinds]
        trajectory = JointTrajectory(joint_names=[f"j{i}" for i in range(1, 7)])
        for index, point in enumerate(xyz):
            stroke = min(max(index - 1, 0), 200)
            wrist = 0.3 / (1 + np.exp(-(stroke - 100) / 4.0))
            trajectory.points.append(JointTrajectoryPoint(
                positions=[point[0] * 5, point[2] * 5, 0.0, 0.0, 0.0, wrist]))
        configs = {1: {"work_speed_m_s": 0.005, "approach_speed_m_s": 0.007, "retreat_speed_m_s": 0.007}}
        limits = [(3.15, 0.7)] * 6
        result, profile = retime_for_label_speeds(trajectory, xyz, xyz, metadata, configs, 100.0, limits)
        t = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in result.points])
        q = np.array([p.positions for p in result.points])
        stops = sorted({w[k] for w in profile["dispense_windows"]
                        for k in ("on_sample", "off_sample", "retract_sample")} | {0, len(t) - 1})
        scale, _ = spline_limit_scale(q, t, stops, limits, 1.0)
        self.assertLessEqual(float(scale.max()), 1.0)
        speed = np.linalg.norm(np.diff(np.asarray(xyz), axis=0), axis=1) / np.diff(t) * 1000
        stroke = speed[1:201]
        self.assertAlmostEqual(float(np.median(stroke)), 5.0, places=3)
        self.assertLess(float(stroke[100]), 4.0)          # slowed where the wrist turns
        self.assertGreater(float(np.mean(stroke >= 4.95)), 0.6)  # most of the stroke keeps 5 mm/s

    def test_feasible_timing_is_unchanged(self):
        positions = np.linspace(0.0, 0.01, 5)[:, None] * np.ones((1, 6))
        times = np.arange(5, dtype=float)
        stretched, _, count = stretch_for_joint_limits(positions, times, {0, 4}, [(3.15, 0.7)] * 6)
        self.assertEqual(count, 0)
        np.testing.assert_allclose(stretched, times)


class SegmentTests(unittest.TestCase):
    def trajectory(self, count=12):
        trajectory = JointTrajectory(joint_names=[f"j{i}" for i in range(1, 7)])
        for index in range(count):
            point = JointTrajectoryPoint(positions=[index * 0.01] * 6, velocities=[0.0] * 6)
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(index * 250_000_000, 10**9)
            trajectory.points.append(point)
        return trajectory

    def test_plan_alternates_moves_and_strokes_and_ends_with_retract(self):
        windows = [{"id": 3, "on_sample": 1, "off_sample": 4}, {"id": 4, "on_sample": 7, "off_sample": 10}]
        plan = ExecutePath.segment_plan(windows, 11)
        self.assertEqual([(s["kind"], s["label"], s["start"], s["end"]) for s in plan], [
            ("move", 3, 0, 1), ("dispense", 3, 1, 4), ("move", 4, 4, 7),
            ("dispense", 4, 7, 10), ("move", 4, 10, 11)])
        self.assertEqual(ExecutePath.segment_plan([], 11),
                         [{"kind": "move", "label": None, "start": 0, "end": 11}])

    def test_plan_with_retract_stops_ends_each_label_at_its_retract(self):
        windows = [{"id": 3, "on_sample": 1, "off_sample": 4, "retract_sample": 5},
                   {"id": 4, "on_sample": 7, "off_sample": 10, "retract_sample": 11}]
        plan = ExecutePath.segment_plan(windows, 11)
        self.assertEqual([(s["kind"], s["label"], s["start"], s["end"]) for s in plan], [
            ("move", 3, 0, 1), ("dispense", 3, 1, 4), ("retract", 3, 4, 5),
            ("move", 4, 5, 7), ("dispense", 4, 7, 10), ("retract", 4, 10, 11)])

    def test_segments_reassemble_the_original_trajectory(self):
        trajectory = self.trajectory()
        rebuilt = []
        for start, end in ((0, 1), (1, 4), (4, 11)):
            segment, offset = ExecutePath.segment_trajectory(trajectory, start, end)
            self.assertAlmostEqual(offset, start * 0.25)
            first = segment.points[0].time_from_start
            self.assertAlmostEqual(first.sec + first.nanosec / 1e9, 0.25)
            for point in segment.points:
                rebuilt.append((offset + point.time_from_start.sec + point.time_from_start.nanosec / 1e9,
                                list(point.positions)))
        original = [(p.time_from_start.sec + p.time_from_start.nanosec / 1e9, list(p.positions))
                    for p in trajectory.points[1:]]
        self.assertEqual(len(rebuilt), len(original))
        for (t1, q1), (t2, q2) in zip(rebuilt, original):
            self.assertAlmostEqual(t1, t2)
            self.assertEqual(q1, q2)
        with self.assertRaises(ValueError):
            ExecutePath.segment_trajectory(trajectory, 4, 4)

    def test_checked_windows_require_selected_labels_and_stops(self):
        trajectory = self.trajectory()
        state = SimpleNamespace(trajectory=trajectory)
        profile = {"dispense_windows": [{"id": 3, "on_sample": 1, "off_sample": 4}]}
        self.assertEqual(ExecutePath.checked_dispense_windows(state, profile, [3]),
                         profile["dispense_windows"])
        with self.assertRaisesRegex(ValueError, "selected labels"):
            ExecutePath.checked_dispense_windows(state, profile, [3, 4])
        with self.assertRaisesRegex(ValueError, "rerun preview"):
            ExecutePath.checked_dispense_windows(state, {}, [3])
        retract = {"dispense_windows": [{"id": 3, "on_sample": 1, "off_sample": 4, "retract_sample": 5}]}
        self.assertEqual(ExecutePath.checked_dispense_windows(state, retract, [3])[0]["retract_sample"], 5)
        trajectory.points[5].velocities = [0.01] * 6
        with self.assertRaisesRegex(ValueError, "not a stop"):
            ExecutePath.checked_dispense_windows(state, retract, [3])
        trajectory.points[4].velocities = [0.01] * 6
        with self.assertRaisesRegex(ValueError, "not a stop"):
            ExecutePath.checked_dispense_windows(state, profile, [3])


class ValidationModeTests(unittest.TestCase):
    def test_minimal_mode_spaces_service_checks(self):
        due = ExecutePath.service_check_due
        times, last, picked = [i * 0.05 for i in range(61)], None, []
        for t in times:
            if due(False, t, last, 1.0):
                picked.append(round(t, 2)); last = t
        self.assertEqual(picked, [0.0, 1.0, 2.0, 3.0])
        self.assertTrue(all(due(True, t, 0.0, 1.0) for t in times))


class SequenceTests(unittest.TestCase):
    def state(self, calls, wait_each_label=True, wait_at_start=True):
        settings = {"wait_for_enter_each_label": wait_each_label,
                    "wait_for_enter_at_path_start": wait_at_start,
                    "dispense_on_dwell_sec": 0.3, "dispense_off_dwell_sec": 0.2}
        state = SimpleNamespace(
            dispense_do=True, dispense_state=False, report={"dispense_output": "REAL"},
            dispense_windows=[{"id": 3, "on_sample": 1, "off_sample": 4},
                              {"id": 4, "on_sample": 7, "off_sample": 10}],
            trajectory=SimpleNamespace(points=[None] * 12), duration=3.0,
            value=settings.__getitem__, get_logger=Logger, save=lambda: None,
            segment_plan=ExecutePath.segment_plan,
            verify_boundary=lambda sample: calls.append(("verify", sample)) or {},
            wait_for_label_confirmation=lambda label: calls.append(("enter", label)),
            dispense_switch=lambda on, label: calls.append(("ON" if on else "OFF", label)),
            pause=lambda seconds: calls.append(("pause", seconds)),
            run_segment=lambda s: calls.append((s["kind"], s["start"], s["end"])) or dict(s),
            verify_current=lambda index, name: calls.append(("final", index)))
        return state

    def test_dispenser_switches_only_around_each_stroke(self):
        calls = []
        ExecutePath.run_segments(self.state(calls))
        self.assertEqual(calls, [
            ("move", 0, 1), ("verify", 1), ("ON", 3), ("pause", 0.3), ("dispense", 1, 4),
            ("OFF", 3), ("pause", 0.2),
            ("move", 4, 7), ("verify", 7), ("enter", 4), ("verify", 7), ("ON", 4), ("pause", 0.3),
            ("dispense", 7, 10), ("OFF", 4), ("pause", 0.2),
            ("move", 10, 11), ("final", -1)])

    def test_with_retract_stops_enter_moves_to_the_next_label(self):
        calls = []
        state = self.state(calls)
        state.dispense_windows = [{"id": 3, "on_sample": 1, "off_sample": 4, "retract_sample": 5},
                                  {"id": 4, "on_sample": 7, "off_sample": 10, "retract_sample": 11}]
        state.wait_for_label_confirmation = lambda label, finished=None: calls.append(("enter", label, finished))
        ExecutePath.run_segments(state)
        self.assertEqual(calls, [
            ("move", 0, 1), ("verify", 1), ("ON", 3), ("pause", 0.3), ("dispense", 1, 4),
            ("OFF", 3), ("pause", 0.2), ("retract", 4, 5),
            ("enter", 4, 3), ("verify", 5),
            ("move", 5, 7), ("verify", 7), ("ON", 4), ("pause", 0.3), ("dispense", 7, 10),
            ("OFF", 4), ("pause", 0.2), ("retract", 10, 11), ("final", -1)])

    def test_first_label_waits_when_path_start_enter_is_off(self):
        calls = []
        ExecutePath.run_segments(self.state(calls, wait_at_start=False))
        self.assertEqual([c for c in calls if c[0] == "enter"], [("enter", 3), ("enter", 4)])

    def test_no_label_enter_when_disabled(self):
        calls = []
        ExecutePath.run_segments(self.state(calls, wait_each_label=False, wait_at_start=False))
        self.assertFalse([c for c in calls if c[0] == "enter"])

    def test_label_yaml_start_hold_overrides_the_launch_dwell(self):
        calls = []
        state = self.state(calls, wait_each_label=False, wait_at_start=False)
        state.label_configs = {3: {"dispense_on_dwell_sec": 0.7}, 4: {"dispense_on_dwell_sec": None}}
        ExecutePath.run_segments(state)
        self.assertEqual([c for c in calls if c[0] == "pause"],
                         [("pause", 0.7), ("pause", 0.2), ("pause", 0.3), ("pause", 0.2)])
        holds = [s.get("dispense_on_dwell_sec") for s in state.report["segments"] if s["kind"] == "dispense"]
        self.assertEqual(holds, [0.7, 0.3])

    def test_dispenser_left_on_is_switched_off_before_motion(self):
        calls = []
        state = self.state(calls)
        state.dispense_state = True
        ExecutePath.run_segments(state)
        self.assertEqual(calls[0], ("OFF", None))


class DispenserSwitchTests(unittest.TestCase):
    def state(self, reply, confirmed_state):
        published = []
        state = SimpleNamespace(
            dispense_do=True, dispense_active=False, dispense_expect_on=False,
            dispense_state=not confirmed_state, report={}, save=lambda: None,
            value=lambda name: 0.05, check_stop=lambda: None,
            dispense_cmd_pub=SimpleNamespace(publish=published.append),
            dispense_set_client=SimpleNamespace(call_async=lambda request: ready(reply)),
            wait=lambda future, *args, **kwargs: future.result(timeout=0.1))
        return state, published

    def test_on_is_confirmed_by_latched_state_and_records_latency(self):
        state, _ = self.state(SimpleNamespace(success=True, message=""), True)
        def spin(node, timeout_sec):
            node.dispense_state = True
        with patch.object(execute_path.rclpy, "spin_once", spin):
            ExecutePath.dispense_switch(state, True, 3)
        self.assertTrue(state.dispense_active and state.dispense_expect_on)
        event = state.report["dispense_events"][0]
        self.assertEqual((event["label"], event["on"], event["output"]), (3, True, "REAL"))
        self.assertIn("confirm_latency_sec", event)

    def test_off_publishes_false_immediately(self):
        state, published = self.state(SimpleNamespace(success=True, message=""), False)
        state.dispense_active = state.dispense_expect_on = True
        def spin(node, timeout_sec):
            node.dispense_state = False
        with patch.object(execute_path.rclpy, "spin_once", spin):
            ExecutePath.dispense_switch(state, False, 3)
        self.assertEqual([m.data for m in published], [False])
        self.assertFalse(state.dispense_active or state.dispense_expect_on)

    def test_rejected_switch_raises(self):
        state, _ = self.state(SimpleNamespace(success=False, message="robot unreachable"), True)
        with self.assertRaisesRegex(RuntimeError, "robot unreachable"):
            ExecutePath.dispense_switch(state, True, 3)

    def test_unconfirmed_state_times_out(self):
        state, _ = self.state(SimpleNamespace(success=True, message=""), True)
        with patch.object(execute_path.rclpy, "spin_once", lambda node, timeout_sec: None):
            with self.assertRaisesRegex(TimeoutError, "did not confirm ON"):
                ExecutePath.dispense_switch(state, True, 3)

    def test_simulated_switch_sends_nothing(self):
        state, published = self.state(None, True)
        state.dispense_do = False
        state.dispense_set_client = None
        ExecutePath.dispense_switch(state, True, 3)
        self.assertEqual(state.report["dispense_events"][0]["output"], "SIMULATED")
        self.assertEqual(published, [])

    def test_disabled_dispenser_still_records_label_steps(self):
        state, published = self.state(None, True)
        state.dispense_do = False
        state.value = {"dispense_enabled": False}.__getitem__
        ExecutePath.dispense_switch(state, True, 3)
        self.assertEqual(state.report["dispense_events"][0]["output"], "DISABLED")
        self.assertEqual(published, [])

    def test_safe_off_never_raises(self):
        state, published = self.state(None, False)
        state.dispense_active = True
        state.wait = lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("no reply"))
        self.assertFalse(ExecutePath.dispense_off_safely(state))
        self.assertFalse(state.dispense_active)
        self.assertEqual([m.data for m in published], [False])
        self.assertIn("no reply", state.report["dispense_final_off_error"])

    def test_holding_check_fails_when_dispenser_drops_out(self):
        state = SimpleNamespace(dispense_expect_on=True, dispense_do=True, dispense_state=False)
        with self.assertRaisesRegex(RuntimeError, "OFF unexpectedly"):
            ExecutePath.check_dispense_holding(state)


class DispenserModeTests(unittest.TestCase):
    def state(self, enabled, windows, mock, with_mock=False):
        settings = {"dispense_enabled": enabled, "dispense_with_mock": with_mock}
        return SimpleNamespace(value=settings.__getitem__, dispense_windows=windows,
                               mock_hardware=mock, report={}, get_logger=Logger)

    def test_mock_hardware_simulates_and_legacy_paths_skip(self):
        windows = [{"id": 3}]
        for args, output in (((True, windows, True), "SIMULATED"),
                             ((True, [], False), "NO_DISPENSE_DATA"),
                             ((False, windows, False), "DISABLED")):
            state = self.state(*args)
            ExecutePath.check_dispenser(state)
            self.assertFalse(state.dispense_do)
            self.assertEqual(state.report["dispense_output"], output)


class SegmentStartTests(unittest.TestCase):
    def test_segment_waits_for_fresh_feedback_before_sending(self):
        from control_msgs.action import FollowJointTrajectory
        from action_msgs.msg import GoalStatus
        order = []
        handle = SimpleNamespace(accepted=True)
        result = SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,
                                 result=SimpleNamespace(error_code=FollowJointTrajectory.Result.SUCCESSFUL,
                                                        error_string=""))

        def done(value):
            future = Future()
            future.set_result(value)
            return future

        handle.get_result_async = lambda: done(result)
        trajectory = JointTrajectory(joint_names=[f"j{i}" for i in range(1, 7)])
        for t in range(3):
            trajectory.points.append(JointTrajectoryPoint(positions=[0.0] * 6, velocities=[0.0] * 6))
            trajectory.points[-1].time_from_start.sec = t
        values = {"path_joint_tolerance_rad": 0.08, "goal_joint_tolerance_rad": 0.0002,
                  "goal_time_tolerance_sec": 3.0, "timeout_margin_sec": 15.0}
        node = SimpleNamespace(
            trajectory=trajectory, value=values.__getitem__, report={}, path_tracking_start=None,
            segment_trajectory=ExecutePath.segment_trajectory,
            wait_state=lambda after_ns=0: order.append("wait_state"),
            action=SimpleNamespace(send_goal_async=lambda goal, feedback_callback=None:
                                   order.append("send") or done(handle)),
            wait=lambda future, timeout=None: future.result(),
            check_stop=lambda: None, check_dispense_holding=lambda: None, fresh=lambda: True,
            on_path_feedback=lambda message: None,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=0)),
            get_logger=lambda: SimpleNamespace(warn=lambda m: None))
        node.run_segment = ExecutePath.run_segment.__get__(node)
        record = node.run_segment({"kind": "move", "label": 1, "start": 0, "end": 2})
        self.assertEqual(order[:2], ["wait_state", "send"])
        self.assertEqual(record["end_sample"], 2)


class StartRecheckTests(unittest.TestCase):
    def node(self, verify_errors):
        calls = []

        def verify():
            calls.append("verify")
            if verify_errors:
                raise verify_errors.pop(0)

        node = SimpleNamespace(report={}, save=lambda: None,
                               verify_precise_start=verify,
                               align_start_with_retry=lambda: calls.append("align"),
                               get_logger=lambda: SimpleNamespace(warn=lambda message: None))
        node.recheck_start_after_wait = ExecutePath.recheck_start_after_wait.__get__(node)
        return node, calls

    def test_in_tolerance_start_is_not_moved(self):
        node, calls = self.node([])
        node.recheck_start_after_wait()
        self.assertEqual(calls, ["verify"])

    def test_drifted_start_is_realigned(self):
        node, calls = self.node([RuntimeError(
            "Precise start position_error_m 0.000100263 exceeds fine_start_position_tolerance_m=0.0001")])
        node.recheck_start_after_wait()
        self.assertEqual(calls, ["verify", "align"])
        self.assertIn("0.000100263", node.report["post_wait_realign_reason"])

    def test_other_failures_still_abort(self):
        node, calls = self.node([RuntimeError("Fresh base_link -> fr5_tool_tcp TF unavailable at precise start")])
        with self.assertRaises(RuntimeError):
            node.recheck_start_after_wait()
        self.assertEqual(calls, ["verify"])


if __name__ == "__main__":
    unittest.main()
