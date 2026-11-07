"""Validate the hollow case geometry without running a robot or MoveIt."""

from pathlib import Path
import sys
import unittest

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from case_obstacle import case_boxes, case_geometry_sha256
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose


class CaseGeometryTests(unittest.TestCase):
    def settings(self):
        config = Path(__file__).resolve().parents[1] / "config/case_obstacle.yaml"
        return yaml.safe_load(config.read_text())["case_obstacle"]["ros__parameters"]

    def test_case_panels_and_camera_column_enclose_robot(self):
        boxes = case_boxes(self.settings())
        self.assertEqual(len(boxes), 11)
        by_name = {box.name: box for box in boxes}
        self.assertEqual(len(by_name), 11)
        self.assertAlmostEqual(by_name["roof"].center[2] + by_name["roof"].size[2] / 2, 1.0)
        walls = [box for box in boxes if box.name.endswith("wall")]
        self.assertAlmostEqual(min(box.center[0] - box.size[0] / 2 for box in walls), -0.9)
        self.assertAlmostEqual(max(box.center[0] + box.size[0] / 2 for box in walls), 0.3)
        self.assertAlmostEqual(min(box.center[1] - box.size[1] / 2 for box in walls), -0.6)
        self.assertAlmostEqual(max(box.center[1] + box.size[1] / 2 for box in walls), 0.6)
        for box in boxes:
            self.assertTrue(all(size > 0 for size in box.size))
        for box in (box for box in boxes if box.name.startswith("floor")):
            covered_x = abs(box.center[0]) <= box.size[0] / 2
            covered_y = abs(box.center[1]) <= box.size[1] / 2
            self.assertFalse(covered_x and covered_y, box.name)

        column = by_name["camera_column"]
        self.assertEqual(column.center[:2], (-0.710, 0.0))
        self.assertEqual(column.size[:2], (0.10002, 0.10002))
        self.assertAlmostEqual(column.center[2] - column.size[2] / 2, 0.466021)
        self.assertAlmostEqual(column.center[2] + column.size[2] / 2, 1.0)

        camera = by_name["camera_body_envelope"]
        self.assertEqual(camera.center, (-0.639249985, -0.000583638, 0.517492529))
        self.assertEqual(camera.size, (0.15, 0.19, 0.13))

    def test_rebased_case_preserves_previous_world_geometry(self):
        settings = self.settings()
        new = case_boxes(settings)
        old = case_boxes({**settings, "yaw_deg": 90.0})
        for before, after in zip(old, new):
            x, y, z = after.center
            for actual, expected in zip((-y, x, z), before.center):
                self.assertAlmostEqual(actual, expected)
            sx, sy, sz = after.size
            self.assertEqual((sy, sx, sz), before.size)

    def test_invalid_base_opening_rejected(self):
        settings = self.settings()
        settings["base_opening_xy_m"] = [1.2, 0.2]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            case_boxes(settings)

    def test_invalid_camera_column_rejected(self):
        settings = self.settings()
        settings["camera_column_bottom_z_m"] = settings["roof_top_z_m"]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            case_boxes(settings)

    def test_case_fingerprint_ignores_stamp_but_detects_geometry(self):
        obj = CollisionObject()
        obj.id = "fr5_case"
        obj.header.frame_id = "base_link"
        primitive = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[1.2, 1.2, 0.015])
        pose = Pose()
        pose.orientation.w = 1.0
        obj.primitives.append(primitive)
        obj.primitive_poses.append(pose)
        before = case_geometry_sha256(obj)
        obj.header.stamp.sec = 100
        self.assertEqual(before, case_geometry_sha256(obj))
        obj.primitive_poses[0].position.x = 0.01
        self.assertNotEqual(before, case_geometry_sha256(obj))


if __name__ == "__main__":
    unittest.main()
