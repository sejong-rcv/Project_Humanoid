from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.geometry import HandPoses, Pose


class PalmAlignmentTest(unittest.TestCase):
    def test_targets_keep_centers_with_z_up_and_x_toward_opposite_hand(self) -> None:
        from igris_pyroki.palm_alignment import gravity_aligned_palm_targets

        palms = HandPoses(
            Pose([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.1, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
        )

        targets = gravity_aligned_palm_targets(
            palms, pelvis_wxyz=[1.0, 0.0, 0.0, 0.0]
        )

        np.testing.assert_allclose(targets.left.position, [0.1, 0.2, 0.3])
        np.testing.assert_allclose(targets.right.position, [0.1, -0.2, 0.3])
        np.testing.assert_allclose(
            rotate_vector(targets.left.wxyz, [1.0, 0.0, 0.0]),
            [0.0, -1.0, 0.0],
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            rotate_vector(targets.right.wxyz, [1.0, 0.0, 0.0]),
            [0.0, 1.0, 0.0],
            atol=1.0e-12,
        )
        for target in (targets.left, targets.right):
            np.testing.assert_allclose(
                rotate_vector(target.wxyz, [0.0, 0.0, 1.0]),
                [0.0, 0.0, 1.0],
                atol=1.0e-12,
            )

    def test_target_z_is_world_up_when_pelvis_is_tilted(self) -> None:
        from igris_pyroki.palm_alignment import gravity_aligned_palm_targets

        half = math.sqrt(0.5)
        pelvis_wxyz = np.array([half, 0.0, half, 0.0])
        palms = HandPoses(
            Pose([0.0, 0.2, 0.0], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.0, -0.2, 0.0], [1.0, 0.0, 0.0, 0.0]),
        )

        targets = gravity_aligned_palm_targets(palms, pelvis_wxyz=pelvis_wxyz)

        for target in (targets.left, targets.right):
            local_z = rotate_vector(target.wxyz, [0.0, 0.0, 1.0])
            np.testing.assert_allclose(
                rotate_vector(pelvis_wxyz, local_z),
                [0.0, 0.0, 1.0],
                atol=1.0e-12,
            )

    def test_rejects_centers_aligned_with_gravity(self) -> None:
        from igris_pyroki.palm_alignment import gravity_aligned_palm_targets

        palms = HandPoses(
            Pose([0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.0, 0.0, -0.2], [1.0, 0.0, 0.0, 0.0]),
        )
        with self.assertRaisesRegex(ValueError, "horizontal separation"):
            gravity_aligned_palm_targets(
                palms, pelvis_wxyz=[1.0, 0.0, 0.0, 0.0]
            )


if __name__ == "__main__":
    unittest.main()
