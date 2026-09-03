from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.grasp_alignment import GraspAlignment, GraspAlignmentConfig
from igris_pyroki._rigid import quaternion_angle


START = HandPoses(
    Pose([0.20, 0.20, 0.30], [1.0, 0.0, 0.0, 0.0]),
    Pose([0.20, -0.20, 0.30], [1.0, 0.0, 0.0, 0.0]),
)
CONTACT = HandPoses(
    Pose([0.40, 0.10, 0.35], [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]),
    Pose([0.40, -0.10, 0.35], [math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5)]),
)
PREGRASP = HandPoses(
    Pose([0.35, 0.18, 0.34], CONTACT.left.wxyz),
    Pose([0.35, -0.18, 0.34], CONTACT.right.wxyz),
)


class GraspAlignmentTest(unittest.TestCase):
    def test_alignment_uses_eight_tenths_minimum_jerk_path(self) -> None:
        alignment = GraspAlignment(GraspAlignmentConfig(duration_s=0.8))
        alignment.start(10.0, START, CONTACT)

        start = alignment.sample(10.0)
        middle = alignment.sample(10.4)
        end = alignment.sample(10.8)

        self.assertEqual(start.progress, 0.0)
        self.assertAlmostEqual(middle.progress, 0.5)
        np.testing.assert_allclose(
            middle.targets.left.position,
            0.5 * (START.left.position + CONTACT.left.position),
        )
        self.assertFalse(middle.complete)
        self.assertEqual(end.progress, 1.0)
        self.assertTrue(end.complete)
        np.testing.assert_allclose(end.targets.right.position, CONTACT.right.position)

    def test_alignment_slerps_rotation_and_clamps_time(self) -> None:
        alignment = GraspAlignment()
        alignment.start(3.0, START, CONTACT)

        before = alignment.sample(2.0)
        middle = alignment.sample(3.4)
        after = alignment.sample(5.0)

        np.testing.assert_array_equal(before.targets.left.wxyz, START.left.wxyz)
        self.assertAlmostEqual(
            quaternion_angle(START.left.wxyz, middle.targets.left.wxyz),
            math.pi / 4.0,
        )
        np.testing.assert_allclose(after.targets.left.wxyz, CONTACT.left.wxyz)
        self.assertTrue(after.complete)

    def test_two_stage_alignment_passes_through_pregrasp_at_half_time(self) -> None:
        alignment = GraspAlignment(GraspAlignmentConfig(duration_s=0.8))
        alignment.start(10.0, START, CONTACT, pregrasp_wrists=PREGRASP)

        first_quarter = alignment.sample(10.2)
        midpoint = alignment.sample(10.4)
        third_quarter = alignment.sample(10.6)

        np.testing.assert_allclose(midpoint.targets.left.position, PREGRASP.left.position)
        np.testing.assert_allclose(midpoint.targets.right.position, PREGRASP.right.position)
        np.testing.assert_allclose(
            first_quarter.targets.left.position,
            0.5 * (START.left.position + PREGRASP.left.position),
        )
        np.testing.assert_allclose(
            third_quarter.targets.right.position,
            0.5 * (PREGRASP.right.position + CONTACT.right.position),
        )
        self.assertAlmostEqual(midpoint.progress, 0.5)
        self.assertFalse(midpoint.complete)

    def test_invalid_duration_and_sampling_before_start_are_rejected(self) -> None:
        for duration in (0.0, -0.1, math.inf):
            with self.subTest(duration=duration):
                with self.assertRaisesRegex(ValueError, "duration_s"):
                    GraspAlignmentConfig(duration_s=duration)

        for standoff in (-0.1, math.inf):
            with self.subTest(standoff=standoff):
                with self.assertRaisesRegex(ValueError, "pregrasp_standoff_m"):
                    GraspAlignmentConfig(pregrasp_standoff_m=standoff)

        with self.assertRaisesRegex(ValueError, "alignment_not_started"):
            GraspAlignment().sample(1.0)


if __name__ == "__main__":
    unittest.main()
