"""The part1 robot-base export must not be moved to the captured TCP pose."""
from pathlib import Path
import csv
import sys
import tempfile
import unittest

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
from path_preview_data import load_path
from path_preview_orientation import DEFAULTS


class Part1AbsolutePathTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.start_file = Path(self.tempdir.name) / "start_pose.yaml"
        self.start_file.write_text(yaml.safe_dump({
            "schema_version": 1, "reference_frame": "base_link",
            "tcp_frame": "fr5_tool_tcp",
            "units": {"position": "m", "orientation": "quaternion_xyzw"},
            "position": {"x": -0.4, "y": -0.4, "z": 0.1},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }))

    def tearDown(self):
        self.tempdir.cleanup()

    def test_part1_uses_absolute_base_link_millimetres_without_yaw_rotation(self):
        settings = yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())[
            "preview_path"]["ros__parameters"]
        csv_file = PACKAGE / "test/data/bonding_path1019_part1_path.csv"
        with csv_file.open() as stream:
            first = next(csv.DictReader(line for line in stream if not line.startswith("#")))
        path = load_path(
            csv_file, self.start_file,
            settings["csv_x_axis"], settings["csv_z_axis"],
            {key: settings[key] for key in DEFAULTS},
            settings["csv_coordinate_mode"], csv_to_base_yaw_deg=settings["csv_to_base_yaw_deg"])
        self.assertEqual(path["csv_coordinate_mode"], "base_link_absolute")
        self.assertEqual(len(path["path_segments"]), 20)
        self.assertEqual(len(path["positions"]), 1688)
        source = [float(first[axis]) / 1000.0 for axis in "xyz"]
        expected = source
        for actual, expected_axis in zip(path["positions"][0], expected):
            self.assertAlmostEqual(actual, expected_axis, places=9)
        self.assertEqual(path["csv_first_point_source_m"], source)
        self.assertAlmostEqual(path["csv_to_base_yaw_deg"], 0.0)
        self.assertNotEqual(path["positions"][0], path["saved_position_m"])

    def test_absolute_mode_rejects_axis_remapping(self):
        settings = yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())[
            "preview_path"]["ros__parameters"]
        with self.assertRaisesRegex(ValueError, "requires csv_x_axis"):
            load_path(settings["csv_file"], settings["start_pose_file"],
                      "+y", "+z", {}, "base_link_absolute")

    def test_absolute_normal_path_needs_no_captured_pose(self):
        settings = yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())[
            "preview_path"]["ros__parameters"]
        orientation = {key: settings[key] for key in DEFAULTS}
        without = load_path(settings["csv_file"], "", "+x", "+z", orientation,
                            "base_link_absolute", csv_to_base_yaw_deg=settings["csv_to_base_yaw_deg"])
        with_pose = load_path(settings["csv_file"], self.start_file, "+x", "+z",
                              orientation, "base_link_absolute",
                              csv_to_base_yaw_deg=settings["csv_to_base_yaw_deg"])
        self.assertEqual(without["positions"], with_pose["positions"])
        self.assertEqual(without["orientations_xyzw"], with_pose["orientations_xyzw"])
        self.assertEqual(without["start_pose_file"], "")
        self.assertIsNone(without["start_pose_sha256"])
        self.assertIsNone(without["saved_position_m"])
        for changes, mode in (({}, "anchor_first"),
                              ({"roll_reference_mode": "saved_x"}, "base_link_absolute"),
                              ({"start_orientation": "blend_saved"}, "base_link_absolute"),
                              ({"orientation_mode": "fixed_saved"}, "base_link_absolute")):
            with self.subTest(changes=changes, mode=mode):
                with self.assertRaisesRegex(ValueError, "start_pose_file is required"):
                    load_path(settings["csv_file"], "", "+x", "+z",
                              {**orientation, **changes}, mode)

    def test_existing_anchor_mode_still_starts_at_saved_tcp(self):
        settings = yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())[
            "preview_path"]["ros__parameters"]
        path = load_path(
            settings["csv_file"], self.start_file, "+x", "+z",
            {key: settings[key] for key in DEFAULTS}, "anchor_first")
        for actual, saved in zip(path["positions"][0], path["saved_position_m"]):
            self.assertAlmostEqual(actual, saved, places=9)


if __name__ == "__main__":
    unittest.main()
