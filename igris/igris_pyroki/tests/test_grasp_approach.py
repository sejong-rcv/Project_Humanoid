from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.grasp_approach import (
    GraspApproachController,
    GraspReadiness,
)
from igris_pyroki.palm_contact import PalmContactConfig, PalmContactModel
from igris_pyroki._rigid import compose_pose


class GraspApproachControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.object_pose = Pose([0.40, 0.0, 0.30], [1.0, 0.0, 0.0, 0.0])
        self.contact = PalmContactModel(
            PalmContactConfig.for_box((0.30, 0.20, 0.15))
        )
        self.controller = GraspApproachController(self.contact)
        self.nominal = self.contact.grasp_palms(self.object_pose)

    def _displaced(self, distance: float) -> HandPoses:
        return HandPoses(
            self.nominal.left.translated([distance, 0.0, 0.0]),
            self.nominal.right.translated([distance, 0.0, 0.0]),
        )

    def test_assist_is_zero_outside_outer_radius_and_one_inside_inner(self) -> None:
        far = self.controller.assist(self._displaced(0.11), self.object_pose)
        near = self.controller.assist(self._displaced(0.01), self.object_pose)

        self.assertEqual(far.weights, (0.0, 0.0))
        np.testing.assert_allclose(
            far.palms.left.position, self._displaced(0.11).left.position
        )
        self.assertEqual(near.weights, (1.0, 1.0))
        np.testing.assert_allclose(near.palms.left.position, self.nominal.left.position)
        np.testing.assert_allclose(
            near.palms.right.position, self.nominal.right.position
        )

    def test_midrange_weight_is_continuous_and_monotonic(self) -> None:
        weights = [
            self.controller.assist(
                self._displaced(distance), self.object_pose
            ).weights[0]
            for distance in (0.099, 0.080, 0.060, 0.040, 0.031)
        ]

        self.assertEqual(weights, sorted(weights))
        self.assertTrue(all(0.0 < value < 1.0 for value in weights))

    def test_orientation_is_unchanged_outside_translation_capture(self) -> None:
        half = math.sin(0.4 / 2.0)
        rotated = HandPoses(
            Pose(
                self.nominal.left.position + [0.11, 0.0, 0.0],
                [math.cos(0.4 / 2.0), 0.0, 0.0, half],
            ),
            Pose(
                self.nominal.right.position + [0.11, 0.0, 0.0],
                [math.cos(0.4 / 2.0), 0.0, 0.0, -half],
            ),
        )

        result = self.controller.assist(rotated, self.object_pose)

        np.testing.assert_array_equal(result.palms.left.wxyz, rotated.left.wxyz)
        np.testing.assert_array_equal(result.palms.right.wxyz, rotated.right.wxyz)

    def test_readiness_uses_solved_fk_and_reports_only_failing_gate(self) -> None:
        solved_wrists = self.contact.wrists_from_palms(self.nominal)
        ready = self.controller.eligibility(
            solved_wrists,
            self.object_pose,
            ik_success=True,
            sources_valid=True,
            collision_free=True,
            joint_limits_ok=True,
        )

        self.assertTrue(ready.ready)
        self.assertEqual(ready.blockers, ())
        displaced = HandPoses(
            solved_wrists.left.translated([0.02, 0.0, 0.0]),
            solved_wrists.right,
        )
        blocked = self.controller.eligibility(
            displaced,
            self.object_pose,
            ik_success=True,
            sources_valid=True,
            collision_free=True,
            joint_limits_ok=True,
        )
        self.assertFalse(blocked.ready)
        self.assertEqual(blocked.blockers, ("left_grasp_position",))

    def test_non_geometric_blockers_have_deterministic_order(self) -> None:
        solved_wrists = self.contact.wrists_from_palms(self.nominal)

        result = self.controller.eligibility(
            solved_wrists,
            self.object_pose,
            ik_success=False,
            sources_valid=False,
            collision_free=False,
            joint_limits_ok=False,
        )

        self.assertEqual(
            result.blockers,
            (
                "source_invalid",
                "ik_invalid",
                "self_collision",
                "joint_limits",
            ),
        )

    def test_readiness_is_geometry_only(self) -> None:
        solved_wrists = self.contact.wrists_from_palms(self.nominal)

        result = self.controller.eligibility(
            solved_wrists,
            self.object_pose,
            ik_success=False,
            sources_valid=False,
            collision_free=False,
            joint_limits_ok=False,
        )

        self.assertIs(result.readiness, GraspReadiness.ALIGNED)
        self.assertFalse(result.ready)

    def test_readiness_distinguishes_near_orientation_from_far_position(self) -> None:
        half_angle = math.pi / 4.0
        quarter_turn = Pose(
            [0.0, 0.0, 0.0],
            [math.cos(half_angle), math.sin(half_angle), 0.0, 0.0],
        )
        near_palms = HandPoses(
            compose_pose(self.nominal.left, quarter_turn),
            compose_pose(self.nominal.right, quarter_turn),
        )
        near = self.controller.eligibility(
            self.contact.wrists_from_palms(near_palms),
            self.object_pose,
            ik_success=True,
            sources_valid=True,
            collision_free=True,
            joint_limits_ok=True,
        )
        far = self.controller.eligibility(
            self.contact.wrists_from_palms(self._displaced(0.08)),
            self.object_pose,
            ik_success=True,
            sources_valid=True,
            collision_free=True,
            joint_limits_ok=True,
        )

        self.assertIs(near.readiness, GraspReadiness.NEAR)
        self.assertIs(far.readiness, GraspReadiness.FAR)


if __name__ == "__main__":
    unittest.main()
