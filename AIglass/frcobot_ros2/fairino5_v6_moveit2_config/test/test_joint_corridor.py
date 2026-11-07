"""Unit checks for the shared preview/execution joint corridor."""

from pathlib import Path
import sys
import unittest

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_corridor import (CORRIDOR_DEFAULTS, constraint_specs, parse_joint_corridor,
                            require_positions, validate_against_robot_limits)


class JointCorridorTests(unittest.TestCase):
    def enabled(self, **overrides):
        return parse_joint_corridor({**CORRIDOR_DEFAULTS,
                                     "joint_corridor_enabled": True, **overrides})

    def test_valid_corridor_produces_moveit_midpoints(self):
        corridor = self.enabled(
            joint_corridor_names=["j1", "j2"],
            joint_corridor_min_rad=[1.0, -1.5],
            joint_corridor_max_rad=[2.0, -0.5])
        self.assertEqual(constraint_specs(corridor),
                         [("j1", 1.5, 0.5), ("j2", -1.0, 0.5)])
        require_positions(corridor, ["j2", "j1"], [-1.0, 1.5], "test")

    def test_outside_sample_is_rejected(self):
        corridor = self.enabled(
            joint_corridor_names=["j1"], joint_corridor_min_rad=[1.0],
            joint_corridor_max_rad=[2.0])
        with self.assertRaisesRegex(ValueError, "j1=2.100000"):
            require_positions(corridor, ["j1"], [2.1], "trajectory")

    def test_bad_arrays_and_robot_limit_escape_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "equal-length"):
            self.enabled(joint_corridor_names=["j1", "j2"],
                         joint_corridor_min_rad=[0.0],
                         joint_corridor_max_rad=[1.0, 1.0])
        corridor = self.enabled(
            joint_corridor_names=["j1"], joint_corridor_min_rad=[-2.0],
            joint_corridor_max_rad=[2.0])
        with self.assertRaisesRegex(ValueError, "exceeds robot limits"):
            validate_against_robot_limits(corridor, {"j1": [-1.0, 1.0]})

    def test_shipped_yaml_enables_corridor_and_contains_fallback_pose(self):
        config = Path(__file__).resolve().parents[1] / "config" / "path_preview.yaml"
        settings = yaml.safe_load(config.read_text())["preview_path"]["ros__parameters"]
        corridor = parse_joint_corridor(settings)
        self.assertTrue(corridor["enabled"])
        self.assertTrue(corridor["apply_to_approach"])
        fallback = [1.463091168093258, -1.0412501798502327, 1.5403217744411197,
                    -0.4823040660516392, 1.5109407160309296, 0.001644093266321873]
        require_positions(corridor, [f"j{i}" for i in range(1, 7)], fallback,
                          "configured fallback")


if __name__ == "__main__":
    unittest.main()
