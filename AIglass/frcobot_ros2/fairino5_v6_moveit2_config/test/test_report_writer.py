"""No hardware: report files are written off the node thread, and short hold-ups of the node
thread (slow eMMC, 2026-11-01) do not turn into "Joint feedback became stale" aborts."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import execute_path
from execute_path import BackgroundWriter, ExecutePath

JOINTS = [f"j{i}" for i in range(1, 7)]


class BackgroundWriterTests(unittest.TestCase):
    def test_newest_text_wins_and_flush_waits_for_the_write(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            release = threading.Event()
            original = execute_path.atomic_write

            def slow_write(target, text):
                release.wait(2.0)  # the disk is "stuck" until released
                original(target, text)

            with patch.object(execute_path, "atomic_write", slow_write):
                writer = BackgroundWriter()
                for index in range(5):
                    writer.submit(path, f"{index}\n")
                self.assertFalse(writer.flush(timeout=0.05))  # submit never waited for the disk
                release.set()
                self.assertTrue(writer.flush(timeout=2.0))
            self.assertEqual(path.read_text(), "4\n")
            self.assertIsNone(writer.error)

    def test_write_errors_are_kept_for_the_final_save(self):
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "not_a_dir"
            blocker.write_text("")
            writer = BackgroundWriter()
            writer.submit(blocker / "result.json", "{}\n")
            self.assertTrue(writer.flush(timeout=2.0))
            self.assertIn("result.json", writer.error)


class SaveTests(unittest.TestCase):
    def node(self, folder):
        node = SimpleNamespace(report={"status": "EXECUTING"}, run_dir=Path(folder) / "runs" / "run1",
                               report_writer=BackgroundWriter())
        node.save = ExecutePath.save.__get__(node)
        return node

    def test_save_is_handed_off_and_final_save_is_written_in_place(self):
        with tempfile.TemporaryDirectory() as folder:
            node = self.node(folder)
            node.save()
            self.assertTrue(node.report_writer.flush(timeout=2.0))
            self.assertEqual(json.loads((node.run_dir / "result.json").read_text())["status"], "EXECUTING")
            node.report["status"] = "SUCCEEDED"
            node.save(sync=True)
            self.assertEqual(json.loads((node.run_dir / "result.json").read_text())["status"], "SUCCEEDED")
            latest = json.loads((node.run_dir.parent / "latest.json").read_text())
            self.assertEqual(latest, {"status": "SUCCEEDED", "result_file": str(node.run_dir / "result.json")})


class FeedbackHoldUpTests(unittest.TestCase):
    def test_boundary_waits_for_new_feedback_before_comparing(self):
        order = []
        trajectory = JointTrajectory(joint_names=JOINTS)
        trajectory.points.append(JointTrajectoryPoint(positions=[0.1] * 6))
        values = {"boundary_joint_tolerance_rad": 0.001, "goal_position_tolerance_m": 0.0005}
        node = SimpleNamespace(
            trajectory=trajectory, value=values.__getitem__,
            state=SimpleNamespace(name=JOINTS, position=[0.1] * 6),
            fresh=lambda: False,  # the last message is old: the old code raised here
            wait_state=lambda after_ns=0: order.append(("wait_state", after_ns)),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=123)),
            fk=lambda positions: (order.append("fk") or np.zeros(3), None),
            reference_tcp_rows=[{"x_m": "0", "y_m": "0", "z_m": "0"}])
        result = ExecutePath.verify_boundary(node, 0)
        self.assertEqual(order, [("wait_state", 123), "fk"])
        self.assertEqual(result["joint_error_rad"], 0.0)

    def test_queued_joint_state_is_let_through_before_calling_feedback_stale(self):
        state = {"fresh": False, "spins": 0}

        def spin_once(node, timeout_sec=None):
            state["spins"] += 1
            if state["spins"] == 3:  # timers ran first, then the queued /joint_states
                state["fresh"] = True

        node = SimpleNamespace(fresh=lambda: state["fresh"])
        with patch.object(execute_path.rclpy, "spin_once", spin_once):
            self.assertTrue(ExecutePath.catch_up_state(node))
        self.assertEqual(state["spins"], 3)

    def test_really_missing_feedback_is_still_stale(self):
        node = SimpleNamespace(fresh=lambda: False)
        with patch.object(execute_path.rclpy, "spin_once", lambda node, timeout_sec=None: None):
            self.assertFalse(ExecutePath.catch_up_state(node, grace_sec=0.05))


if __name__ == "__main__":
    unittest.main()
