from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np

from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.realtime.transforms import compose_pose, quaternion_angle
from igris_pyroki.vr_object_fusion import (
    VirtualObjectFusion,
    VrControllerSample,
)


def vr_sample(
    chest: Pose,
    left: Pose,
    right: Pose,
    sequence: int,
) -> VrControllerSample:
    timestamp = 10.0 + sequence * 0.01
    return VrControllerSample(
        poses=UpperBodyPoses(chest, left, right),
        source_timestamp_s=timestamp,
        received_at_s=timestamp + 0.001,
        sequence=sequence,
        valid=True,
        session_id="viser-vr-1",
    )


def yaw_pose(value: Pose, angle: float) -> Pose:
    rotation = Pose(
        [0.0, 0.0, 0.0],
        [math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)],
    )
    return compose_pose(rotation, value)


class VirtualObjectFusionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fusion = VirtualObjectFusion()
        self.chest = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        self.left = Pose([0.40, 0.20, 0.20], [1.0, 0.0, 0.0, 0.0])
        self.right = Pose([0.40, -0.20, 0.20], [1.0, 0.0, 0.0, 0.0])
        self.lock = self.fusion.capture(
            vr_sample(self.chest, self.left, self.right, 1)
        )

    def test_capture_builds_identity_aligned_midpoint_frame(self) -> None:
        np.testing.assert_allclose(
            self.lock.chest_virtual_object.position, [0.40, 0.0, 0.20]
        )
        self.assertLess(
            quaternion_angle(
                self.lock.chest_virtual_object.wxyz,
                np.asarray([1.0, 0.0, 0.0, 0.0]),
            ),
            1e-12,
        )

    def test_equal_controller_translation_produces_same_virtual_object_delta(self) -> None:
        delta = np.asarray([0.03, -0.02, 0.01])

        result = self.fusion.fuse(
            vr_sample(
                self.chest,
                self.left.translated(delta),
                self.right.translated(delta),
                2,
            )
        )

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_allclose(result.delta.position, delta, atol=1e-9)
        self.assertLess(result.closure.position_m, 1e-9)
        self.assertLess(result.closure.orientation_rad, 1e-9)

    def test_common_chest_and_controller_motion_cancels(self) -> None:
        common = np.asarray([0.5, -0.3, 0.2])

        result = self.fusion.fuse(
            vr_sample(
                self.chest.translated(common),
                self.left.translated(common),
                self.right.translated(common),
                2,
            )
        )

        self.assertTrue(result.success, result.reasons)
        np.testing.assert_allclose(result.delta.position, np.zeros(3), atol=1e-9)
        self.assertLess(
            quaternion_angle(result.delta.wxyz, np.asarray([1.0, 0.0, 0.0, 0.0])),
            1e-9,
        )

    def test_equal_controller_yaw_produces_yaw_object_delta(self) -> None:
        angle = 0.10
        result = self.fusion.fuse(
            vr_sample(
                self.chest,
                yaw_pose(self.left, angle),
                yaw_pose(self.right, angle),
                2,
            )
        )

        expected = np.asarray(
            [math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)]
        )
        self.assertTrue(result.success, result.reasons)
        self.assertLess(quaternion_angle(result.delta.wxyz, expected), 1e-8)

    def test_warning_disagreement_reduces_motion_scale_without_blocking(self) -> None:
        result = self.fusion.fuse(
            vr_sample(
                self.chest,
                self.left.translated([0.010, 0.0, 0.0]),
                self.right.translated([-0.010, 0.0, 0.0]),
                2,
            )
        )

        self.assertTrue(result.success, result.reasons)
        self.assertGreater(result.motion_scale, 0.0)
        self.assertLess(result.motion_scale, 1.0)
        self.assertAlmostEqual(result.closure.position_m, 0.020)

    def test_blocked_disagreement_retains_last_accepted_delta(self) -> None:
        accepted = self.fusion.fuse(
            vr_sample(
                self.chest,
                self.left.translated([0.01, 0.0, 0.0]),
                self.right.translated([0.01, 0.0, 0.0]),
                2,
            )
        )
        rejected = self.fusion.fuse(
            vr_sample(
                self.chest,
                self.left.translated([0.08, 0.0, 0.0]),
                self.right.translated([-0.08, 0.0, 0.0]),
                3,
            )
        )

        self.assertTrue(accepted.success)
        self.assertFalse(rejected.success)
        self.assertIn("operator_closure_position", rejected.reasons)
        np.testing.assert_array_equal(rejected.delta.position, accepted.delta.position)
        np.testing.assert_array_equal(rejected.pose.position, accepted.pose.position)

    def test_advisory_closure_advances_without_motion_scaling(self) -> None:
        fusion = VirtualObjectFusion(advisory_closure=True)
        fusion.capture(vr_sample(self.chest, self.left, self.right, 1))

        result = fusion.fuse(
            vr_sample(
                self.chest,
                self.left.translated([0.08, 0.0, 0.0]),
                self.right.translated([-0.04, 0.0, 0.0]),
                2,
            )
        )

        self.assertTrue(result.success, result.reasons)
        self.assertEqual(result.reasons, ())
        self.assertIn("operator_closure_position", result.warnings)
        self.assertEqual(result.motion_scale, 1.0)
        np.testing.assert_allclose(result.delta.position, [0.02, 0.0, 0.0])

    def test_changed_source_session_retains_and_reports_fault_reason(self) -> None:
        value = vr_sample(self.chest, self.left, self.right, 2)
        changed = dataclasses.replace(value, session_id="viser-vr-2")

        result = self.fusion.fuse(changed)

        self.assertFalse(result.success)
        self.assertEqual(result.reasons, ("vr_session_changed",))
        np.testing.assert_allclose(result.delta.position, np.zeros(3))

    def test_out_of_order_sequence_retains_and_reports_fault_reason(self) -> None:
        result = self.fusion.fuse(
            vr_sample(self.chest, self.left, self.right, 1)
        )

        self.assertFalse(result.success)
        self.assertEqual(result.reasons, ("vr_sequence_not_progressing",))
        np.testing.assert_allclose(result.delta.position, np.zeros(3))

    def test_degenerate_controller_baseline_is_rejected_at_capture(self) -> None:
        fusion = VirtualObjectFusion()

        with self.assertRaisesRegex(ValueError, "degenerate_controller_baseline"):
            fusion.capture(vr_sample(self.chest, self.left, self.left, 1))

    def test_facing_palm_normals_use_common_finger_axis_for_object_frame(self) -> None:
        half = math.pi / 4.0
        facing_left = Pose(
            self.left.position,
            [math.cos(half), 0.0, 0.0, -math.sin(half)],
        )
        facing_right = Pose(
            self.right.position,
            [math.cos(half), 0.0, 0.0, math.sin(half)],
        )
        fusion = VirtualObjectFusion()

        record = fusion.capture(
            vr_sample(self.chest, facing_left, facing_right, 1)
        )

        self.assertLess(
            quaternion_angle(
                record.chest_virtual_object.wxyz,
                np.asarray([1.0, 0.0, 0.0, 0.0]),
            ),
            1e-9,
        )


if __name__ == "__main__":
    unittest.main()
