from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.geometry import Pose, PoseDelta


class GeometryTest(unittest.TestCase):
    def test_pose_normalizes_and_owns_quaternion(self) -> None:
        raw = np.array([2.0, 0.0, 0.0, 0.0])
        pose = Pose([1.0, 2.0, 3.0], raw)
        raw[0] = 0.0

        np.testing.assert_array_equal(pose.wxyz, [1.0, 0.0, 0.0, 0.0])
        self.assertFalse(pose.position.flags.writeable)
        self.assertFalse(pose.wxyz.flags.writeable)

    def test_zero_quaternion_and_nonfinite_vectors_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            Pose([np.nan, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])

    def test_delta_composes_translation_and_quaternion(self) -> None:
        pose = Pose([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        delta = PoseDelta(
            [0.0, 2.0, 0.0],
            [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
        )

        actual = delta.apply(pose)

        np.testing.assert_allclose(actual.position, [1.0, 2.0, 0.0])
        np.testing.assert_allclose(actual.wxyz, delta.wxyz)

    def test_translated_preserves_orientation(self) -> None:
        pose = Pose([1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0])
        actual = pose.translated([0.1, -0.2, 0.3])

        np.testing.assert_allclose(actual.position, [1.1, 1.8, 3.3])
        np.testing.assert_array_equal(actual.wxyz, pose.wxyz)


if __name__ == "__main__":
    unittest.main()
