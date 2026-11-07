"""Geometry checks for nozzle-off lead segments around an unchanged CSV path."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from path_preview_data import extend_motion_path


class MotionLeadTests(unittest.TestCase):
    def test_leads_leave_process_path_unchanged_and_reach_cruise_distance(self):
        process = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.1, 0.0, 0.0]]
        original = {"positions": process, "unoffset_positions": process,
                    "orientations_xyzw": [[0, 0, 0, 1]] * 3,
                    "tool_axes_base": [[0, 0, -1]] * 3,
                    "surface_normals_base": [[0, 0, -1]] * 3,
                    "length_m": 0.1}
        extended = extend_motion_path(original, 3.0, 0.4, 1.1)
        ramp = (0.003 ** 2) / (2 * 0.0004)
        self.assertAlmostEqual(extended["lead_in_distance_m"], ramp * 1.1)
        self.assertEqual(extended["process_positions"], process)
        self.assertEqual(extended["positions"][extended["process_start_index"]:
                                               extended["process_end_index"] + 1], process)
        self.assertAlmostEqual(extended["positions"][0][0], -ramp * 1.1)
        self.assertAlmostEqual(extended["positions"][-1][0], 0.1 + ramp * 1.1)
        lead_count = extended["process_start_index"]
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(extended["positions"][:lead_count + 1], axis=0), axis=1)),
                             0.002 + 1e-12)
        self.assertEqual(len(extended["orientations_xyzw"]), len(extended["positions"]))
        self.assertEqual(original["positions"], process)

    def test_lead_factor_must_exceed_ramp_distance(self):
        data = {"positions": [[0, 0, 0], [0.1, 0, 0]], "length_m": 0.1}
        with self.assertRaisesRegex(ValueError, "factor"):
            extend_motion_path(data, 3.0, 0.4, 1.0)


if __name__ == "__main__":
    unittest.main()
