"""Rebasing changes TCP coordinates without moving the arm in world."""
import importlib.util
import math
import signal
from pathlib import Path
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import xacro
from launch import LaunchContext
from launch_ros.utilities import evaluate_parameters

PACKAGE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_gripper", PACKAGE / "launch/demo_gripper.launch.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def poses(xml, values):
    result = {"base_link": np.eye(4)}
    pending = list(ET.fromstring(xml).findall("joint"))
    while pending:
        count = len(pending)
        for joint in list(pending):
            parent = joint.find("parent").get("link")
            if parent not in result:
                continue
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
            if joint.get("type") == "revolute":
                axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
                transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(
                    axis * values[joint.get("name")]).as_matrix()
            result[joint.find("child").get("link")] = result[parent] @ transform
            pending.remove(joint)
        if len(pending) == count:
            raise AssertionError("Disconnected URDF")
    return result


class DemoBaseFrameTests(unittest.TestCase):
    @staticmethod
    def launch_nodes(mode):
        context = LaunchContext()
        context.launch_configurations.update(
            mode=mode,
            controller_ip="10.2.3.4",
            base_yaw_deg="90.0",
            initial_positions_file="initial_positions_dispenser.yaml",
            use_rviz="false",
        )
        return context, demo.launch_nodes(context)

    def test_read_only_and_real_modes_use_the_dispenser_model(self):
        for mode in ("read_only", "real"):
            with self.subTest(mode=mode):
                context, nodes = self.launch_nodes(mode)
                control = next(node for node in nodes
                               if vars(node).get("_Node__node_executable") == "ros2_control_node")
                description = evaluate_parameters(
                    context, vars(control)["_Node__parameters"])[0]["robot_description"]
                self.assertIn('<link name="dispenser_tcp"', description)
                self.assertIn('<link name="fr5_tool_tcp"', description)
                self.assertNotIn("mock_components/GenericSystem", description)
                self.assertIn("fairino_hardware/FairinoHardwareInterface", description)
                self.assertIn('<param name="controller_ip">10.2.3.4</param>', description)
                self.assertIn(
                    f'<param name="read_only">{mode == "read_only"}</param>', description)
                self.assertIn(
                    f'<param name="fallback_to_initial_positions">{mode == "read_only"}</param>',
                    description)

                move_group = next(node for node in nodes
                                  if vars(node).get("_Node__node_executable") == "move_group")
                move_group_parameters = evaluate_parameters(
                    context, vars(move_group)["_Node__parameters"])
                self.assertEqual(move_group_parameters[-1]["allow_trajectory_execution"],
                                 mode != "read_only")
                self.assertEqual(vars(control)["_ExecuteLocal__respawn"], mode == "real")
                self.assertEqual(vars(move_group)["_ExecuteLocal__respawn"], mode == "real")

                spawned = [vars(node).get("_Node__arguments", [None])[0] for node in nodes
                           if vars(node).get("_Node__node_executable") == "spawner"]
                if mode == "real":
                    handlers = [vars(node).get("_RegisterEventHandler__event_handler")
                                for node in nodes]
                    start = next(handler for handler in handlers
                                 if type(handler).__name__ == "OnProcessStart" and
                                 vars(handler)["_OnActionEventBase__action_matcher"] is control)
                    stop = next(handler for handler in handlers
                                if type(handler).__name__ == "OnProcessExit" and
                                vars(handler)["_OnActionEventBase__action_matcher"] is control)
                    on_start = vars(start)["_OnActionEventBase__on_event"]
                    on_exit = vars(stop)["_OnActionEventBase__on_event"]
                    first = on_start(None, context)
                    cleanup = on_exit(None, context)
                    self.assertEqual(len(cleanup), 3)
                    second = on_start(None, context)
                    self.assertTrue(all(before is not after
                                        for before, after in zip(first, second)))
                    moveit_signal = vars(cleanup[1])["_EmitEvent__event"]
                    moveit_target = vars(moveit_signal)["_ProcessTargetedEvent__process_matcher"]
                    self.assertTrue(moveit_target(move_group))
                    self.assertFalse(moveit_target(control))
                    self.assertEqual(vars(moveit_signal)["_SignalProcess__signal"], signal.SIGKILL)
                    signal_event = vars(cleanup[2])["_EmitEvent__event"]
                    targets = vars(signal_event)["_ProcessTargetedEvent__process_matcher"]
                    self.assertTrue(all(targets(node) for node in first))
                    self.assertTrue(all(not targets(node) for node in second))
                    spawned += [vars(node)["_Node__arguments"][0] for node in second]
                    case_start = next(handler for handler in handlers
                                      if type(handler).__name__ == "OnProcessStart" and
                                      vars(handler)["_OnActionEventBase__action_matcher"] is move_group)
                    case_stop = next(handler for handler in handlers
                                     if type(handler).__name__ == "OnProcessExit" and
                                     vars(handler)["_OnActionEventBase__action_matcher"] is move_group)
                    load_case = vars(case_start)["_OnActionEventBase__on_event"]
                    stop_case = vars(case_stop)["_OnActionEventBase__on_event"]
                    old_case = load_case(None, context)[0]
                    self.assertEqual(vars(old_case)["_Node__node_executable"], "case_obstacle.py")
                    self.assertEqual(len(stop_case(None, context)), 1)
                    self.assertIsNot(load_case(None, context)[0], old_case)
                else:
                    self.assertTrue(any(vars(node).get("_Node__node_executable") == "case_obstacle.py"
                                        for node in nodes))  # load_case defaults to true
                self.assertIn("joint_state_broadcaster", spawned)
                self.assertEqual("fairino5_controller" in spawned, mode != "read_only")

    def test_rebase_preserves_all_physical_links_and_tip_in_world(self):
        original = xacro.process_file(str(PACKAGE / "config/fairino5_v6_with_dispenser.urdf.xacro"),
                                      mappings={"use_mock_hardware": "false",
                                                "read_only": "true"}).toxml()
        srdf = (PACKAGE / "config/fairino5_v6_with_dispenser.srdf").read_text()
        config = SimpleNamespace(robot_description={"robot_description": original},
                                 robot_description_semantic={"robot_description_semantic": srdf})
        demo.rebase_description(config, math.pi / 2)
        revised = config.robot_description["robot_description"]
        world_from_base = np.eye(4)
        world_from_base[:3, :3] = Rotation.from_euler("z", math.pi / 2).as_matrix()
        for angles in ([0.0] * 6, [1.4, -1.0, 1.5, -0.48, 1.51, 0.1]):
            joints = dict(zip([f"j{i}" for i in range(1, 7)], angles))
            before, after = poses(original, joints), poses(revised, joints)
            for name, transform in before.items():
                renamed = "fr5_base_native" if name == "base_link" else name
                np.testing.assert_allclose(world_from_base @ after[renamed], transform, atol=1e-12)
            x, y, z = before["fr5_tool_tcp"][:3, 3]
            np.testing.assert_allclose(after["fr5_tool_tcp"][:3, 3], [y, -x, z], atol=1e-12)
            np.testing.assert_allclose(after["fr5_tool_tcp"], after["dispenser_tcp"], atol=1e-12)
        semantic = ET.fromstring(config.robot_description_semantic["robot_description_semantic"])
        self.assertEqual(semantic.find("group/chain").get("base_link"), "base_link")
        self.assertTrue(any(pair.get("link1") == "fr5_base_native"
                            for pair in semantic.findall("disable_collisions")))


if __name__ == "__main__":
    unittest.main()
