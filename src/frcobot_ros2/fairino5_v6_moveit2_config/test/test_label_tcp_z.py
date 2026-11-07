"""No hardware: per-label nozzle TCP height (tcp_z_mm) in label YAML."""
from pathlib import Path
import sys
import unittest

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
from label_path_config import config_text, load_label_configs, validate_config  # noqa: E402
from path_preview_data import load_path  # noqa: E402
from path_preview_orientation import DEFAULTS  # noqa: E402
from path_trajectory import tool_tcp_z_mm  # noqa: E402

BASE = {"id": 1, "work_speed_m_s": 0.002, "approach_speed_m_s": 0.02, "retreat_speed_m_s": 0.02,
        "target_max_tilt_deg": 10, "max_tilt_deg": 12, "max_surface_normal_deviation_deg": 80}
TEST_CSV = PACKAGE / "path_div/dispense_test_path.csv"


def settings():
    return yaml.safe_load((PACKAGE / "config/path_preview.yaml").read_text())["preview_path"]["ros__parameters"]


def load(config, reference):
    cfg = settings()
    return load_path(TEST_CSV, "", cfg["csv_x_axis"], cfg["csv_z_axis"], {k: cfg[k] for k in DEFAULTS},
                     cfg["csv_coordinate_mode"], [1], {1: config}, cfg["csv_to_base_yaw_deg"], reference)


class LabelTcpZTest(unittest.TestCase):
    def test_missing_or_null_keeps_the_urdf_tcp(self):
        self.assertIsNone(validate_config(dict(BASE), 1)["tcp_z_mm"])
        self.assertIsNone(validate_config({**BASE, "tcp_z_mm": None}, 1)["tcp_z_mm"])
        self.assertEqual(validate_config({**BASE, "tcp_z_mm": 6.7}, 1)["tcp_z_mm"], 6.7)

    def test_bad_values_and_unknown_keys_are_rejected(self):
        for value in (0, -1, 31, "6.5", float("nan")):
            with self.assertRaises(ValueError):
                validate_config({**BASE, "tcp_z_mm": value}, 1)
        with self.assertRaises(ValueError):
            validate_config({**BASE, "tcp_x_mm": 1.0}, 1)

    def test_start_hold_is_optional_and_bounded(self):
        self.assertIsNone(validate_config(dict(BASE), 1)["dispense_on_dwell_sec"])
        config = validate_config({**BASE, "dispense_on_dwell_sec": 0.5}, 1)
        self.assertEqual(config["dispense_on_dwell_sec"], 0.5)
        self.assertEqual(validate_config(yaml.safe_load(config_text(config)), 1), config)
        self.assertEqual(validate_config({**BASE, "dispense_on_dwell_sec": 0}, 1)["dispense_on_dwell_sec"], 0.0)
        for bad in (-0.1, 11, "0.5"):
            with self.assertRaises(ValueError):
                validate_config({**BASE, "dispense_on_dwell_sec": bad}, 1)

    def test_speed_typed_in_mm_s_is_refused(self):
        with self.assertRaisesRegex(ValueError, "m/s"):
            validate_config({**BASE, "work_speed_m_s": 2}, 1)
        with self.assertRaisesRegex(ValueError, "m/s"):
            validate_config({**BASE, "approach_speed_m_s": 20}, 1)
        self.assertEqual(validate_config({**BASE, "work_speed_m_s": 0.0015}, 1)["work_speed_m_s"], 0.0015)

    def test_speed_zones_are_validated(self):
        zone = {"s_from_mm": 130, "s_to_mm": 165, "speed_m_s": 0.001}
        self.assertEqual(validate_config({**BASE, "speed_zones": [zone]}, 1)["speed_zones"],
                         [{"s_from_mm": 130.0, "s_to_mm": 165.0, "speed_m_s": 0.001}])
        self.assertEqual(validate_config(dict(BASE), 1)["speed_zones"], [])
        for bad in ({**zone, "speed_m_s": 1}, {**zone, "s_to_mm": 100}, {"s_from_mm": 1, "s_to_mm": 2}):
            with self.assertRaises(ValueError):
                validate_config({**BASE, "speed_zones": [bad]}, 1)
        config = validate_config({**BASE, "speed_zones": [zone]}, 1)
        self.assertEqual(validate_config(yaml.safe_load(config_text(config)), 1), config)

    def test_generated_yaml_round_trips_with_tcp_z(self):
        for value in (None, 6.8):
            config = validate_config({**BASE, "tcp_z_mm": value}, 1)
            self.assertEqual(validate_config(yaml.safe_load(config_text(config)), 1), config)

    def test_label_targets_move_against_the_tool_axis(self):
        plain = load(validate_config(dict(BASE), 1), 6.5)
        higher = load(validate_config({**BASE, "tcp_z_mm": 7.0}, 1), 6.5)
        same = load(validate_config({**BASE, "tcp_z_mm": 6.5}, 1), 6.5)
        delta = np.asarray(higher["positions"]) - np.asarray(plain["positions"])
        axes = np.asarray(plain["tool_axes_base"])
        # 0.5 mm longer TCP: every target moves 0.5 mm opposite the tool axis (up for a vertical tool).
        np.testing.assert_allclose(delta, -0.0005 * axes, atol=1e-12)
        np.testing.assert_allclose(delta[:, 2], 0.0005, atol=1e-9)
        np.testing.assert_allclose(same["positions"], plain["positions"], atol=1e-15)
        self.assertEqual(higher["path_segments"][0]["tcp_shift_mm"], 0.5)
        self.assertEqual(higher["unoffset_positions"], plain["unoffset_positions"])

    def test_tcp_z_zones_move_only_their_stroke_section_with_blends(self):
        plain = load(validate_config({**BASE, "tcp_z_mm": 7.0}, 1), 6.5)
        rows = plain["point_metadata"]
        s_values = [row["s_mm"] for row in rows]
        end = max(s for s in s_values if s is not None)
        zone = {"s_from_mm": 20.0, "s_to_mm": end - 20.0, "lift_mm": -1.5}
        zoned = load(validate_config({**BASE, "tcp_z_mm": 7.0, "tcp_z_zones": [zone]}, 1), 6.5)
        delta_mm = (np.asarray(zoned["positions"]) - np.asarray(plain["positions"]))[:, 2] * 1000.0
        for s, d in zip(s_values, delta_mm):
            if s is None or s <= 17.0 or s >= end - 17.0:          # outside zone and blends: label height
                self.assertAlmostEqual(d, 0.0, places=9)
            elif 20.0 <= s <= end - 20.0:                            # inside: 1.5 mm lower (tool axis is down)
                self.assertAlmostEqual(d, -1.5, places=9)
            else:                                                    # blend: between the two
                self.assertTrue(-1.5 < d < 0.0, (s, d))
        lifted = load(validate_config({**BASE, "tcp_z_mm": 7.0, "tcp_z_zones": [{**zone, "lift_mm": 1.5}]}, 1), 6.5)
        lifted_mm = (np.asarray(lifted["positions"]) - np.asarray(plain["positions"]))[:, 2] * 1000.0
        inside = [d for s, d in zip(s_values, lifted_mm) if s is not None and 20.0 <= s <= end - 20.0]
        np.testing.assert_allclose(inside, 1.5, atol=1e-9)   # positive lift_mm = nozzle higher (base +Z)
        segment = zoned["path_segments"][0]
        self.assertEqual(segment["tcp_z_zones"], [zone])
        self.assertEqual(segment["tcp_shift_mm"], 0.5)
        np.testing.assert_allclose(segment["tcp_shift_range_mm"], [-1.0, 0.5], atol=1e-9)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            validate_config({**BASE, "tcp_z_zones": [zone, {**zone, "s_from_mm": zone["s_to_mm"] - 1.0,
                                                             "s_to_mm": zone["s_to_mm"] + 5.0}]}, 1)
        with self.assertRaisesRegex(ValueError, "within"):
            validate_config({**BASE, "tcp_z_zones": [{**zone, "lift_mm": 4.0}]}, 1)
        with self.assertRaisesRegex(ValueError, "from the URDF TCP"):
            load(validate_config({**BASE, "tcp_z_mm": 8.0, "tcp_z_zones": [{**zone, "lift_mm": 2.0}]}, 1), 6.5)
        config = validate_config({**BASE, "tcp_z_mm": 7.0, "tcp_z_zones": [zone]}, 1)
        self.assertEqual(validate_config(yaml.safe_load(config_text(config)), 1), config)

    def test_far_from_urdf_is_refused_as_a_unit_slip(self):
        with self.assertRaisesRegex(ValueError, "millimetres"):
            load(validate_config({**BASE, "tcp_z_mm": 0.55}, 1), 6.5)
        load(validate_config({**BASE, "tcp_z_mm": 5.5}, 1), 6.5)  # 1 mm lower is fine

    def test_tcp_z_needs_the_urdf_reference(self):
        with self.assertRaises(ValueError):
            load(validate_config({**BASE, "tcp_z_mm": 7.0}, 1), None)

    def test_reference_comes_from_the_tool_urdf(self):
        value = tool_tcp_z_mm((PACKAGE / "urdf/fr5_dispenser_tool.urdf").read_text())
        self.assertTrue(0 < value < 30)

    def test_every_label_yaml_offers_tcp_z(self):
        files = list(PACKAGE.glob("path_div/*/yaml_file/label_*.yaml"))
        self.assertTrue(files)
        for path in files:
            document = yaml.safe_load(path.read_text())
            self.assertIn("tcp_z_mm", document, path)

    def test_records_carry_tcp_z_for_execute(self):
        bundle = load_label_configs(TEST_CSV, "1", PACKAGE / "path_div/dispense_test_path", {
            key: value for key, value in BASE.items() if key != "id"})
        self.assertIn("tcp_z_mm", bundle["records"][0])


if __name__ == "__main__":
    unittest.main()
