"""No hardware: serialization, malformed timing, spline oracle and scene fingerprints."""
import copy
from concurrent.futures import Future
from types import SimpleNamespace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import yaml

import numpy as np
from scipy.interpolate import BPoly
from moveit_msgs.msg import RobotTrajectory, PlanningScene, CollisionObject
from geometry_msgs.msg import Pose, TransformStamped
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from path_trajectory import (pack_trajectory, unpack_trajectory, strict_json, interpolation_samples,
                             model_fingerprint, remove_redundant_tcp_samples, retime_for_tcp_speed,
                             retime_for_label_speeds, fine_alignment_trajectory,
                             label_sample_ranges, project_point_to_polyline)
from execute_path import ExecutePath, corridor_violations, interpolation_arrays
from joint_corridor import require_positions
from path_trajectory import JOINTS


class TrajectoryTests(unittest.TestCase):
    def test_label_sample_ranges_share_transition_endpoint(self):
        xyz = [[index * 0.001, 0.0, 0.0] for index in range(8)]
        metadata = ([{"label": 2}] * 4) + ([{"label": 3}] * 4)
        self.assertEqual(label_sample_ranges(xyz, xyz, metadata), [
            {"id": 2, "start_sample": 0, "end_sample": 3},
            {"id": 3, "start_sample": 3, "end_sample": 7},
        ])

    def test_csv_boundary_is_located_between_tcp_samples(self):
        index, fraction, distance = project_point_to_polyline(
            [[0, 0, 0], [0.002, 0, 0], [0.004, 0, 0]], [0.0015, 0, 0])
        self.assertEqual(index, 0)
        self.assertAlmostEqual(fraction, 0.75)
        self.assertAlmostEqual(distance, 0.0)

    def test_fine_alignment_starts_and_ends_at_rest_with_bounded_dynamics(self):
        names = [f"j{i}" for i in range(1, 7)]
        target = [0.005 * i for i in range(6)]
        trajectory = fine_alignment_trajectory(names, [0.0] * 6, target, 3.0)
        self.assertEqual(list(trajectory.points[0].positions), [0.0] * 6)
        self.assertEqual(list(trajectory.points[-1].positions), target)
        self.assertEqual(list(trajectory.points[0].velocities), [0.0] * 6)
        self.assertEqual(list(trajectory.points[-1].velocities), [0.0] * 6)
        samples = list(interpolation_samples(trajectory, 0.05, 0.001))
        self.assertLess(max(float(np.max(np.abs(row[2]))) for row in samples), 0.013)
        self.assertLess(max(float(np.max(np.abs(row[3]))) for row in samples), 0.017)
        with self.assertRaisesRegex(ValueError, "Invalid fine alignment"):
            fine_alignment_trajectory(names, [0.0] * 6, [float("nan")] * 6, 3.0)

    def trajectory(self):
        result = RobotTrajectory()
        result.joint_trajectory.joint_names = [f"j{i}" for i in range(1,7)]
        result.joint_trajectory.header.frame_id = "base_link"
        # Intentionally nonzero and dissimilar derivatives, so dropped derivatives fail the oracle.
        for i in range(2):
            q = [0.1*j+i*0.2 for j in range(6)]
            v = [0.01*(j+1)*(1 if i else -1) for j in range(6)]
            a = [0.02*(j+1)*(1 if i else -1) for j in range(6)]
            point = JointTrajectoryPoint(positions=q, velocities=v, accelerations=a)
            point.time_from_start.sec = i
            point.time_from_start.nanosec = i*123456789
            result.joint_trajectory.points.append(point)
        return result

    def test_lossless_derivatives_and_nanoseconds(self):
        expected = self.trajectory().joint_trajectory
        actual = unpack_trajectory(strict_json(json.dumps(pack_trajectory(self.trajectory()))))
        self.assertEqual(actual, expected)

    def test_tcp_retiming_preserves_path_and_reaches_cruise_speed(self):
        trajectory = self.trajectory().joint_trajectory
        trajectory.points = []
        xyz = []
        for index in range(31):
            x = index * 0.001
            xyz.append([x, 0.0, 0.0])
            point = JointTrajectoryPoint(positions=[x * (joint + 1) for joint in range(6)])
            point.time_from_start.sec = index
            trajectory.points.append(point)
        retimed, profile = retime_for_tcp_speed(trajectory, xyz, 1.5, 0.2)
        self.assertEqual([point.positions for point in retimed.points],
                         [point.positions for point in trajectory.points])
        self.assertEqual(trajectory.points[-1].time_from_start.sec, 30)
        self.assertEqual(list(retimed.points[0].velocities), [0.0] * 6)
        self.assertEqual(list(retimed.points[-1].velocities), [0.0] * 6)
        times = np.array([point.time_from_start.sec + point.time_from_start.nanosec / 1e9
                          for point in retimed.points])
        speed = 1.0 / np.diff(times)  # 1 mm per segment
        np.testing.assert_allclose(speed[10:20], 1.5, atol=1e-8)
        self.assertLess(speed[0], 1.5)
        self.assertGreater(profile["cruise_end_time_sec"], profile["cruise_start_time_sec"])
        self.assertEqual(len(unpack_trajectory(pack_trajectory(SimpleNamespace(
            joint_trajectory=retimed, multi_dof_joint_trajectory=SimpleNamespace(points=[])))).points), 31)

    def test_tcp_retiming_rejects_unreachable_cruise_and_duplicate_points(self):
        trajectory = self.trajectory().joint_trajectory
        trajectory.points.append(copy.deepcopy(trajectory.points[-1]))
        xyz = [[0, 0, 0], [0.0001, 0, 0], [0.0002, 0, 0]]
        with self.assertRaisesRegex(ValueError, "too short"):
            retime_for_tcp_speed(trajectory, xyz, 1.5, 0.2)
        xyz[-1] = xyz[-2]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            retime_for_tcp_speed(trajectory, xyz, 1.5, 0.2)

    def test_per_label_retiming_stops_at_start_and_end(self):
        trajectory = self.trajectory().joint_trajectory
        trajectory.points = []
        xyz = []
        kinds = ["approach", "start", "path", "path", "end", "retract"]
        metadata = []
        for index, kind in enumerate(kinds):
            x = index * 0.001
            xyz.append([x, 0.0, 0.0])
            trajectory.points.append(JointTrajectoryPoint(
                positions=[x * (joint + 1) for joint in range(6)]))
            metadata.append({"label": 7, "type": kind})
        configs = {7: {"work_speed_m_s": 0.0033, "approach_speed_m_s": 0.1,
                       "retreat_speed_m_s": 0.08}}
        result, profile = retime_for_label_speeds(
            trajectory, xyz, xyz, metadata, configs, 20.0)
        self.assertEqual(profile["mode"], "per_label")
        self.assertEqual(profile["stop_samples"], [0, 1, 4, 5])
        self.assertEqual(profile["label_sample_ranges"], [{
            "id": 7, "start_sample": 0, "end_sample": 5,
            "start_time_sec": 0.0, "end_time_sec": profile["duration_sec"],
            "duration_sec": profile["duration_sec"],
        }])
        for index in profile["stop_samples"]:
            self.assertEqual(list(result.points[index].velocities), [0.0] * 6)
        times = [point.time_from_start.sec + point.time_from_start.nanosec / 1e9
                 for point in result.points]
        self.assertEqual(times[0], 0.0)
        self.assertTrue(all(right > left for left, right in zip(times, times[1:])))

    def test_redundant_tcp_samples_are_removed_only_when_joints_match(self):
        trajectory = self.trajectory().joint_trajectory
        trajectory.points = []
        xyz = []
        for index, x in enumerate((0.0, 0.001, 0.001, 0.002, 0.003)):
            trajectory.points.append(JointTrajectoryPoint(positions=[x] * 6))
            xyz.append([x, 0.0, 0.0])
        filtered, filtered_xyz, keep = remove_redundant_tcp_samples(trajectory, xyz)
        self.assertEqual(keep, [0, 1, 3, 4])
        self.assertEqual(len(filtered.points), 4)
        self.assertEqual(len(filtered_xyz), 4)
        self.assertEqual(len(trajectory.points), 5)
        trajectory.points[2].positions[5] += 0.01
        with self.assertRaisesRegex(ValueError, "joints change"):
            remove_redundant_tcp_samples(trajectory, xyz)

    def test_tf_speed_uses_sensor_timestamps_and_only_cruise_samples(self):
        rows = [{"trajectory_time_sec": i * .05, "tf_stamp_sec": i * .05,
                 "tf_tcp_x_m": i * .05 * .0015, "tf_tcp_y_m": 0.0, "tf_tcp_z_m": 0.0}
                for i in range(20)]
        ExecutePath.add_tf_speed_samples(rows, {"target_tcp_speed_mm_s": 1.5,
            "cruise_start_time_sec": .2, "cruise_end_time_sec": .8})
        self.assertNotIn("tf_cruise_speed_error_mm_s", rows[4])
        self.assertAlmostEqual(rows[10]["tf_tcp_speed_mm_s"], 1.5, places=8)
        self.assertAlmostEqual(rows[10]["tf_cruise_speed_error_mm_s"], 0.0, places=8)
        self.assertNotIn("tf_cruise_speed_error_mm_s", rows[19])

    def test_reject_unsafe_samples(self):
        original = pack_trajectory(self.trajectory())
        mutations = [
            lambda x: x['points'][1].update(time_from_start={'sec':0,'nanosec':0}),
            lambda x: x['points'][1].update(time_from_start={'sec':-1,'nanosec':0}),
            lambda x: x['points'][1].update(time_from_start={'sec':1,'nanosec':10**9}),
            lambda x: x['points'][0].update(time_from_start={'sec':1,'nanosec':0}),
            lambda x: x['points'][1]['positions'].__setitem__(0,float('nan')),
            lambda x: x['points'][1]['velocities'].__setitem__(0,float('inf')),
            lambda x: x['points'][1].update(velocities=[]),
            lambda x: x['joint_names'].__setitem__(0,'j2'),
        ]
        for mutation in mutations:
            data = copy.deepcopy(original)
            mutation(data)
            with self.assertRaises(ValueError):
                unpack_trajectory(data)
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
            with self.assertRaises(ValueError):
                strict_json(raw)

    def test_splines_match_independent_scipy_oracle(self):
        for derivatives in (0,1,2):
            trajectory = self.trajectory().joint_trajectory
            if derivatives < 2:
                for p in trajectory.points: p.accelerations = []
            if derivatives < 1:
                for p in trajectory.points: p.velocities = []
            times = [0., 1.123456789]
            values = [[list(p.positions)] + ([list(p.velocities)] if derivatives >= 1 else [])
                      + ([list(p.accelerations)] if derivatives == 2 else []) for p in trajectory.points]
            polynomial = BPoly.from_derivatives(times, values)
            for t,q,v,a in interpolation_samples(trajectory,0.05,0.02):
                np.testing.assert_allclose(q,polynomial(t),atol=1e-12)
                np.testing.assert_allclose(v,polynomial(t,nu=1),atol=1e-12)
                np.testing.assert_allclose(a,polynomial(t,nu=2) if derivatives else np.zeros(6),atol=1e-12)

    def test_validation_arrays_match_spline_samples(self):
        for derivatives in (0,1,2):
            trajectory = self.trajectory().joint_trajectory
            third = copy.deepcopy(trajectory.points[1])
            third.positions = [q+0.3 for q in third.positions]
            third.time_from_start.sec, third.time_from_start.nanosec = 1, 900000000
            trajectory.points.append(third)
            if derivatives < 2:
                for p in trajectory.points: p.accelerations = []
            if derivatives < 1:
                for p in trajectory.points: p.velocities = []
            samples = list(interpolation_samples(trajectory,0.05,0.02))
            times, q, v, a = interpolation_arrays(trajectory,0.05,0.02)
            np.testing.assert_array_equal(times,[row[0] for row in samples])
            for column, values in ((q,1),(v,2),(a,3)):
                np.testing.assert_allclose(column,[row[values] for row in samples],atol=1e-12)
        with self.assertRaisesRegex(ValueError,"too many validation samples"):
            interpolation_arrays(trajectory,0.05,0.02,max_samples=10)

    def test_corridor_mask_matches_require_positions(self):
        corridor = {"enabled": True, "apply_to_approach": False,
                    "bounds_rad": {"j2": (-0.5, 0.5), "j4": (0.0, 1.0)}}
        rows = np.zeros((7, 6))
        rows[:, 3] = 0.5
        rows[1, 1] = 0.5 + 5e-10
        rows[2, 1] = 0.5 + 2e-9
        rows[3, 1] = -0.6
        rows[4, 3] = 1.1
        rows[5, 3] = float("nan")
        rows[6, 0] = 9.0
        def raises(names, row):
            try:
                require_positions(corridor, names, row, "row")
            except ValueError:
                return True
            return False
        mask = corridor_violations(corridor, JOINTS, rows)
        self.assertEqual(mask.tolist(), [raises(JOINTS, row) for row in rows])
        self.assertEqual(mask.tolist(), [False, False, True, True, True, True, False])
        self.assertFalse(corridor_violations({**corridor, "enabled": False}, JOINTS, rows).any())
        self.assertTrue(corridor_violations(corridor, JOINTS[:3], rows[:, :3]).all())
        self.assertTrue(raises(JOINTS[:3], rows[0, :3]))

    def test_hardware_mode_changes_keep_model_but_geometry_does_not(self):
        xml='<robot name="fr5"><link name="tool"/><ros2_control name="hw"><param name="read_only">true</param></ros2_control></robot>'
        self.assertEqual(model_fingerprint(xml),model_fingerprint(xml.replace('true','false')))
        self.assertNotEqual(model_fingerprint(xml),model_fingerprint(xml.replace('name="tool"','name="other"')))

    def test_scene_fingerprint_tracks_geometry_not_timestamps(self):
        scene = PlanningScene()
        transform = TransformStamped(child_frame_id='fixed')
        transform.header.frame_id = 'base_link'
        scene.fixed_frame_transforms = [transform]
        pose = Pose()
        pose.orientation.w = 1.
        obj = CollisionObject(id='box', primitives=[SolidPrimitive(type=1,dimensions=[.1,.1,.1])],primitive_poses=[pose])
        obj.header.frame_id = 'base_link'
        scene.world.collision_objects = [obj]
        before = ExecutePath.scene_hash(scene)
        scene.world.collision_objects[0].header.stamp.sec = 20
        scene.fixed_frame_transforms[0].header.stamp.sec = 20
        self.assertEqual(before,ExecutePath.scene_hash(scene))
        scene.world.collision_objects[0].primitive_poses[0].position.x += .01
        self.assertNotEqual(before,ExecutePath.scene_hash(scene))
        scene.world.collision_objects[0].primitive_poses[0].position.x -= .01
        scene.fixed_frame_transforms[0].transform.translation.y += .01
        self.assertNotEqual(before,ExecutePath.scene_hash(scene))

    def test_cancel_resolves_late_acceptance_then_confirms_terminal_state(self):
        result = Future()
        def ready(value):
            future = Future()
            future.set_result(value)
            return future
        def cancel():
            result.set_result(SimpleNamespace(status=5))
            return ready(SimpleNamespace(goals_canceling=["goal"]))
        handle = SimpleNamespace(accepted=True, get_result_async=lambda:result, cancel_goal_async=cancel)
        state = SimpleNamespace(goal_response=ready(handle), action_handle=None, goal_result=None,
                                report={}, value=lambda name:0.1,
                                wait=lambda future,*args,**kwargs:future.result(timeout=0.1))
        self.assertTrue(ExecutePath.cancel_pending(state))
        self.assertTrue(state.report["cancel_acknowledged"])
        self.assertEqual(state.report["terminal_action_status"],5)

    def test_unresolved_goal_acceptance_cannot_claim_termination(self):
        state = SimpleNamespace(goal_response=Future(), action_handle=None, goal_result=None,
                                report={}, value=lambda name:0.001,
                                wait=lambda future,*args,**kwargs:future.result(timeout=0.001))
        self.assertFalse(ExecutePath.cancel_pending(state))
        self.assertIn("cancel_error",state.report)

    def test_large_path_start_error_gets_one_forced_moveit_retry_without_raising_limit(self):
        moves = []
        readings = iter((0.00536, 0.00015))
        state = SimpleNamespace(
            report={"scene_sha256": "unchanged"},
            value=lambda name: 0.005 if name == "fine_start_max_correction_rad" else 0.2,
            check_stop=lambda: None, wait_state=lambda: None,
            precise_start_errors=lambda: {"joint_error_rad": next(readings)},
            save=lambda: None, recheck_files=lambda: None,
            scene=lambda: object(), scene_hash=lambda _scene: "unchanged",
            move_joint_target=lambda *args, **kwargs: moves.append((args, kwargs)),
            get_logger=lambda: SimpleNamespace(warn=lambda _message: None))
        clock = iter(i * 0.1 for i in range(100))
        with patch("execute_path.time.monotonic", side_effect=lambda: next(clock)), \
                patch("execute_path.rclpy.spin_once"):
            ExecutePath.settle_and_retry_path_start(state, {"j1": 1.0})
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][1], {"execute": True, "force_plan": True})
        self.assertAlmostEqual(state.report["start_after_approach_settle"]["joint_error_rad"], 0.00536)
        self.assertAlmostEqual(state.report["start_after_approach_retry"]["joint_error_rad"], 0.00015)

    def test_execution_prechecks_direct_path_start_only(self):
        calls = []
        trajectory = SimpleNamespace(
            joint_names=list(JOINTS),
            points=[SimpleNamespace(positions=[1.0] * 6),
                    SimpleNamespace(positions=[2.0] * 6)])
        state = SimpleNamespace(
            report={}, trajectory=trajectory,
            move_joint_target=lambda *args, **kwargs: calls.append((args, kwargs)),
            get_logger=lambda: SimpleNamespace(info=lambda _message: None))

        ExecutePath.plan_approaches(state)

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][1], "path_start")
        self.assertNotIn("explicit_start", calls[0][1])
        self.assertTrue(state.report["approach_plans_checked"])

    def test_moveit_approach_checks_feedback_after_action_completion(self):
        def ready(value):
            future = Future()
            future.set_result(value)
            return future

        result = SimpleNamespace(status=4, result=SimpleNamespace(error_code=SimpleNamespace(val=1)))
        handle = SimpleNamespace(accepted=True, get_result_async=lambda: ready(result))
        values = {"approach_scale": 0.03, "service_timeout_sec": 15.0,
                  "fine_start_settle_sec": 0.2, "start_joint_tolerance_rad": 0.01}
        state = SimpleNamespace(
            state=SimpleNamespace(name=list(JOINTS), position=[0.02] * len(JOINTS)),
            report={}, move_action=SimpleNamespace(send_goal_async=lambda _goal: ready(handle)),
            value=lambda name: values[name], fresh=lambda: True,
            wait_action_server=lambda *_args: None, check_stop=lambda: None,
            get_logger=lambda: SimpleNamespace(info=lambda _message: None),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100)),
            wait=lambda future, *_args: future.result(), save=lambda: None,
            verify_current=lambda *_args: None)
        calls = []
        def wait_state(after_ns=0):
            calls.append(after_ns)
            if len(calls) == 2:
                state.state.position = [0.005] * len(JOINTS)
        state.wait_state = wait_state
        clock = iter(i * 0.1 for i in range(100))
        with patch("execute_path.time.monotonic", side_effect=lambda: next(clock)), \
                patch("execute_path.rclpy.spin_once"):
            ExecutePath.move_joint_target(state, dict.fromkeys(JOINTS, 0.0),
                                          "path_start", execute=True, force_plan=True)
        record = state.report["approach_steps"][-1]
        self.assertEqual(calls, [100, 100])
        self.assertAlmostEqual(record["joint_error_at_action_success_rad"], 0.02)
        self.assertAlmostEqual(record["final_joint_error_rad"], 0.005)

    def test_controller_goal_defaults_bound_moveit_approach(self):
        package = Path(__file__).resolve().parents[1]
        controller = yaml.safe_load((package / "config/ros2_controllers.yaml").read_text())[
            "fairino5_controller"]["ros__parameters"]["constraints"]
        execution = yaml.safe_load((package / "config/path_execution.yaml").read_text())[
            "execute_path"]["ros__parameters"]
        for joint in JOINTS:
            # check_controller requires 0 < goal <= start_joint_tolerance_rad.
            self.assertGreater(controller[joint]["goal"], 0)
            self.assertLessEqual(controller[joint]["goal"], execution["start_joint_tolerance_rad"])
        self.assertGreater(controller["goal_time"], 0)

    def test_execution_rejects_controller_without_active_goal_tolerances(self):
        parameter = lambda **kwargs: SimpleNamespace(**kwargs)
        def parameters(node, names):
            if node == "move_group":
                return {"allow_trajectory_execution": parameter(bool_value=True)}
            values = {
                "joints": parameter(string_array_value=list(JOINTS)),
                "command_interfaces": parameter(string_array_value=["position"]),
                "interpolation_method": parameter(string_value="splines"),
                "constraints.goal_time": parameter(double_value=0.0),
            }
            values.update({f"constraints.{joint}.goal": parameter(double_value=0.0)
                           for joint in JOINTS})
            return {name: values[name] for name in names}
        controllers = [SimpleNamespace(name="fairino5_controller", state="active",
                                       type="joint_trajectory_controller/JointTrajectoryController"),
                       SimpleNamespace(name="joint_state_broadcaster", state="active")]
        state = SimpleNamespace(parameters=parameters,
                                service=lambda *_args: SimpleNamespace(controller=controllers),
                                value=lambda _name: 0.01, report={}, save=lambda: None)
        with self.assertRaisesRegex(RuntimeError, "restart demo_gripper.launch.py"):
            ExecutePath.check_controller(state)

    def test_precise_start_retries_once_without_relaxing_tolerance(self):
        calls = []
        def align():
            calls.append("align")
            if len(calls) == 1:
                raise RuntimeError("Precise start position_error_m 0.000100731 exceeds fine_start_position_tolerance_m=0.0001")
        state = SimpleNamespace(
            fine_align_start=align, report={}, save=lambda: None,
            get_logger=lambda: SimpleNamespace(warn=lambda _message: None),
            value=lambda _name: 0.5, check_stop=lambda: None,
            wait_state=lambda: calls.append("fresh_state"))
        clock = iter(i * 0.1 for i in range(100))
        with patch("execute_path.time.monotonic", side_effect=lambda: next(clock)), \
                patch("execute_path.rclpy.spin_once"):
            ExecutePath.align_start_with_retry(state)
        self.assertEqual(calls, ["align", "fresh_state", "align"])
        self.assertIn("0.000100731", state.report["fine_start_retry_reason"])


if __name__ == '__main__':
    unittest.main()
