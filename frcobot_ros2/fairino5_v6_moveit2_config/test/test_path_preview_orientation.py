"""Check the surface-normal constraint without starting ROS or a robot."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from path_preview_orientation import DEFAULTS, generate


class SurfaceNormalTests(unittest.TestCase):
    def geometry(self):
        positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.02, 0.0]])
        outer = positions.copy()
        inner = positions + [0.5, 0.0, -np.sqrt(3.0) / 2.0]
        return positions, positions, outer, inner, [1.0, 0.0, 0.0, 0.0]

    def settings(self, **overrides):
        return {**DEFAULTS, "orientation_mode": "surface_normal",
                "start_orientation": "surface_normal", "target_max_tilt_deg": 75.0,
                "max_tilt_deg": 75.0,
                "cone_soft_transition_deg": 2.0,
                "max_surface_normal_deviation_deg": 5.0,
                "tangent_smoothing_window": 1, "normal_smoothing_window": 1,
                **overrides}

    def test_normal_is_followed_within_configured_limit(self):
        data = generate(*self.geometry(), self.settings())
        self.assertLess(data["orientation_metrics"]["max_surface_normal_deviation_deg"], 1e-5)

    def test_tight_base_cone_rejects_large_normal_error(self):
        with self.assertRaisesRegex(ValueError, "TCP axis differs from the CSV surface normal"):
            generate(*self.geometry(), self.settings(target_max_tilt_deg=10.0))

    def test_target_cone_stays_inside_hard_safety_limit(self):
        data = generate(*self.geometry(), self.settings(
            target_max_tilt_deg=1.0, max_tilt_deg=2.0,
            cone_soft_transition_deg=0.5,
            max_surface_normal_deviation_deg=80.0))
        assert data["orientation_metrics"]["max_tilt_deg"] <= 1.000001

    def test_saved_start_orientation_rejected_when_it_breaks_normal_limit(self):
        with self.assertRaisesRegex(ValueError, "TCP axis differs from the CSV surface normal"):
            generate(*self.geometry(), self.settings(start_orientation="blend_saved"))


if __name__ == "__main__":
    unittest.main()
