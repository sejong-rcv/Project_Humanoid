from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki import RobotConfiguration
from igris_pyroki.assets import load_default_pose, urdf_path, validate_urdf


class AssetTest(unittest.TestCase):
    def test_bundled_urdf_and_every_mesh_resolve(self) -> None:
        with urdf_path() as path:
            self.assertTrue(path.is_file())
        validation = validate_urdf()
        self.assertEqual(len(validation.body_joint_names), 31)
        self.assertEqual(len(validation.hand_joint_names), 8)
        self.assertEqual(validation.missing_meshes, ())
        self.assertEqual(validation.mesh_reference_count, 142)
        self.assertEqual(validation.stl_file_count, 108)

    def test_default_pose_is_complete_and_inside_limits(self) -> None:
        pose = load_default_pose()
        np.testing.assert_array_equal(RobotConfiguration.default().q_sdk, pose.q_sdk)
        self.assertEqual(pose.q_sdk.shape, (31,))
        validation = validate_urdf()
        for name, value in pose.to_dict().items():
            lower, upper = validation.joint_limits[name]
            self.assertLessEqual(lower, value)
            self.assertLessEqual(value, upper)


if __name__ == "__main__":
    unittest.main()
