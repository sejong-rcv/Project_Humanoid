from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.palm_contact import PalmContactConfig, PalmContactModel


IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])


class PalmContactModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PalmContactConfig.for_box((0.30, 0.20, 0.15))
        self.model = PalmContactModel(self.config)

    def test_wrist_palm_round_trip_is_exact(self) -> None:
        wrists = HandPoses(
            Pose([0.30, 0.24, 0.40], IDENTITY.wxyz),
            Pose([0.30, -0.24, 0.40], IDENTITY.wxyz),
        )

        palms = self.model.palms_from_wrists(wrists)
        returned = self.model.wrists_from_palms(palms)

        np.testing.assert_allclose(returned.left.position, wrists.left.position)
        np.testing.assert_allclose(returned.right.position, wrists.right.position)
        self.assertAlmostEqual(abs(returned.left.wxyz @ wrists.left.wxyz), 1.0)
        self.assertAlmostEqual(abs(returned.right.wxyz @ wrists.right.wxyz), 1.0)

    def test_default_grasp_sites_are_on_lateral_box_faces(self) -> None:
        palms = self.model.grasp_palms(IDENTITY)

        np.testing.assert_allclose(palms.left.position, [0.0, 0.10, 0.0])
        np.testing.assert_allclose(palms.right.position, [0.0, -0.10, 0.0])
        residuals = self.model.residuals(palms, IDENTITY)
        self.assertEqual(residuals.left.position_m, 0.0)
        self.assertEqual(residuals.right.position_m, 0.0)
        self.assertLess(residuals.left.orientation_rad, 1e-12)
        self.assertLess(residuals.right.orientation_rad, 1e-12)

    def test_residual_uses_palm_contact_not_wrist_origin(self) -> None:
        nominal = self.model.grasp_palms(IDENTITY)
        displaced = HandPoses(
            nominal.left.translated([0.012, 0.0, 0.0]),
            nominal.right.translated([0.0, 0.0, -0.008]),
        )

        residuals = self.model.residuals(displaced, IDENTITY)

        self.assertAlmostEqual(residuals.left.position_m, 0.012)
        self.assertAlmostEqual(residuals.right.position_m, 0.008)
        self.assertLess(residuals.max_orientation_rad, math.radians(1e-6))

    def test_default_palm_normals_face_toward_box_center(self) -> None:
        from igris_pyroki.realtime.transforms import rotate_vector

        palms = self.model.grasp_palms(IDENTITY)
        left_normal = rotate_vector(palms.left.wxyz, [1.0, 0.0, 0.0])
        right_normal = rotate_vector(palms.right.wxyz, [1.0, 0.0, 0.0])

        np.testing.assert_allclose(left_normal, [0.0, -1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(right_normal, [0.0, 1.0, 0.0], atol=1e-12)

    def test_invalid_box_dimensions_are_rejected(self) -> None:
        for dimensions in ((0.3, 0.2), (0.3, 0.0, 0.15), (0.3, math.nan, 0.15)):
            with self.subTest(dimensions=dimensions):
                with self.assertRaises(ValueError):
                    PalmContactConfig.for_box(dimensions)


if __name__ == "__main__":
    unittest.main()
