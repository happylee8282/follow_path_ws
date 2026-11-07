"""The camera's local Z half-turn must preserve its mount and viewing axis."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
from tf_connect import load_camera_transforms, load_config


class CameraTfRotationTests(unittest.TestCase):
    def test_camera_x_reverses_without_moving_camera_or_view_axis(self):
        config = load_config(PACKAGE / "config/tf_config.yaml")
        transforms, _ = load_camera_transforms(config, PACKAGE / "urdf/fr5_bonding_cell.urdf")
        camera = transforms[1]
        translation = camera.transform.translation
        np.testing.assert_allclose([translation.x, translation.y, translation.z],
                                   [-0.6405, -0.001641, 0.476021], atol=1e-12)
        orientation = camera.transform.rotation
        new = Rotation.from_quat([orientation.x, orientation.y,
                                  orientation.z, orientation.w]).as_matrix()
        old = Rotation.from_euler("xyz", [3.141593, 0.026045, 1.570796]).as_matrix()
        np.testing.assert_allclose(new[:, 0], -old[:, 0], atol=1e-12)
        np.testing.assert_allclose(new[:, 1], -old[:, 1], atol=1e-12)
        np.testing.assert_allclose(new[:, 2], old[:, 2], atol=1e-12)
        optical = transforms[2]
        self.assertEqual(optical.header.frame_id, "zivid_link")
        self.assertEqual(optical.child_frame_id, "zivid_optical_frame")


if __name__ == "__main__":
    unittest.main()
