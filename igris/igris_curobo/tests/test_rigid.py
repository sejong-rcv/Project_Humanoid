from __future__ import annotations

import unittest

import numpy as np

from igris_ik._rigid import (
    compose_pose,
    inverse_pose,
    quaternion_angle,
    relative_pose,
    rotate_vector,
    slerp_wxyz,
)
from igris_ik.geometry import Pose


def _quaternion_z(angle: float) -> np.ndarray:
    return np.asarray([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])


class RigidTransformTest(unittest.TestCase):
    def test_compose_inverse_and_relative_are_consistent(self) -> None:
        pose = Pose([0.2, -0.1, 0.4], _quaternion_z(np.pi / 2.0))

        identity = compose_pose(pose, inverse_pose(pose))

        np.testing.assert_allclose(identity.position, np.zeros(3), atol=1.0e-12)
        np.testing.assert_allclose(
            np.abs(identity.wxyz), [1.0, 0.0, 0.0, 0.0], atol=1.0e-12
        )
        np.testing.assert_allclose(
            relative_pose(pose, pose).position, np.zeros(3), atol=1.0e-12
        )

    def test_composition_rotates_child_translation_in_parent_frame(self) -> None:
        parent = Pose([1.0, 2.0, 3.0], _quaternion_z(np.pi / 2.0))
        child = Pose([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])

        result = compose_pose(parent, child)

        np.testing.assert_allclose(result.position, [1.0, 3.0, 3.0], atol=1.0e-12)
        np.testing.assert_allclose(
            rotate_vector(parent.wxyz, [1.0, 0.0, 0.0]),
            [0.0, 1.0, 0.0],
            atol=1.0e-12,
        )

    def test_transform_functions_reject_non_pose_inputs(self) -> None:
        identity = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "Pose"):
            compose_pose(identity, object())  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "Pose"):
            inverse_pose(object())  # type: ignore[arg-type]

    def test_slerp_endpoints_and_angle(self) -> None:
        a = np.array([1.0, 0.0, 0.0, 0.0])
        b = np.array([np.cos(0.5), 0.0, 0.0, np.sin(0.5)])

        np.testing.assert_allclose(slerp_wxyz(a, b, 0.0), a)
        np.testing.assert_allclose(slerp_wxyz(a, b, 1.0), b)
        self.assertLess(abs(quaternion_angle(a, b) - 1.0), 1e-12)


if __name__ == "__main__":
    unittest.main()
