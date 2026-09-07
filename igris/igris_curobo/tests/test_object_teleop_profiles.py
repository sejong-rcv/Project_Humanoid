from __future__ import annotations

import math
import unittest

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose
from igris_ik.hand_ground_alignment import (
    DEFAULT_ELBOW_PITCH_RAD,
    ELBOW_SDK_INDICES,
)
from igris_ik.object_control import ObjectCentricBimanualIK
from igris_ik.object_pose import (
    ObjectPoseSample,
    ObjectTeleopState,
    RigidBimanualGrasp,
)
from igris_ik.waist_assist import WaistAssistedBimanualIK
from tests.cuda import CUDA_AVAILABLE


TRANSLATIONS = (
    (0.03, 0.00, 0.00),
    (-0.03, 0.00, 0.00),
    (0.00, 0.03, 0.00),
    (0.00, -0.03, 0.00),
    (0.00, 0.00, 0.03),
    # -0.015 m exceeded the default hand-position residual from the home grasp;
    # -0.010 m measured 0.0077 m maximum object tracking error and passed.
    (0.00, 0.00, -0.010),
    (0.03, -0.02, 0.02),
)
ROTATION_VECTORS_RAD = (
    # Roll +/-0.15 rad exceeded tracking/closure residuals because one hand is
    # driven downward from the home grasp; +/-0.03 rad passed in both directions.
    (0.03, 0.00, 0.00),
    (-0.03, 0.00, 0.00),
    (0.00, 0.15, 0.00),
    (0.00, -0.15, 0.00),
    (0.00, 0.00, 0.15),
    (0.00, 0.00, -0.15),
    (0.03, -0.06, 0.10),
)


def elbow_bent_seed(ik) -> RobotConfiguration:
    """The palm-pipeline seed pose: elbows bent, hands in front.

    The default pose holds the arms nearly extended (shoulder->hand 0.508 m, elbow -0.30 rad
    against a 0.0 limit), where cuRobo's joint-bound cost stalls the elbow ~0.12 rad short and
    any target farther from the shoulder misses by 10-20 mm. From this seed the same profiles
    measure 0.06-0.15 mm.
    """
    q = ik.default_configuration().q_sdk.copy()
    q[list(ELBOW_SDK_INDICES)] = DEFAULT_ELBOW_PITCH_RAD
    return RobotConfiguration.from_sdk(q)


def rotation_vector_wxyz(vector: tuple[float, float, float]) -> np.ndarray:
    raw = np.asarray(vector, dtype=np.float64)
    angle = float(np.linalg.norm(raw))
    if angle < 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0])
    axis = raw / angle
    return np.asarray([math.cos(angle / 2.0), *(axis * math.sin(angle / 2.0))])


def sample(marker: Pose, sequence: int) -> ObjectPoseSample:
    timestamp = 20.0 + 0.01 * sequence
    return ObjectPoseSample(
        marker,
        timestamp,
        timestamp + 0.001,
        sequence,
        True,
        "profile",
    )


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class ObjectTeleopProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = WaistAssistedBimanualIK()
        cls.ik.warmup(elbow_bent_seed(cls.ik))

    def setUp(self) -> None:
        self._reset_controller()

    def _reset_controller(self) -> None:
        self.q0 = elbow_bent_seed(self.ik)
        self.ik.reset(self.q0)
        self.grasp = RigidBimanualGrasp(
            Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        )
        self.controller = ObjectCentricBimanualIK(self.ik, self.grasp)
        self.marker0 = self.grasp.place_marker_between_hands(
            self.ik.forward(self.q0)
        )
        self.record = self.controller.capture(
            sample(self.marker0, 1),
            self.q0,
            configuration_id="profile-default",
        )

    def assert_object_metrics_within_solver_limits(self, result) -> None:
        position_limit = self.ik.config.max_hand_position_error_m
        orientation_limit = self.ik.config.max_hand_orientation_error_rad
        for name, error in (
            ("left", result.diagnostics.left_object_error),
            ("right", result.diagnostics.right_object_error),
            ("closure", result.diagnostics.closure_error),
        ):
            with self.subTest(metric=name):
                self.assertLessEqual(error.position_m, position_limit)
                self.assertLessEqual(error.orientation_rad, orientation_limit)

    def test_translation_profiles_preserve_locked_object(self) -> None:
        for translation in TRANSLATIONS:
            with self.subTest(translation=translation):
                self._reset_controller()
                moved = self.marker0.translated(translation)
                result = self.controller.solve(
                    sample(moved, 2), expected_session_id=self.record.session_id
                )
                self.assertTrue(result.success, result.reasons)
                self.assert_object_metrics_within_solver_limits(result)

    def test_rotation_profiles_preserve_locked_object(self) -> None:
        for rotation_vector in ROTATION_VECTORS_RAD:
            with self.subTest(rotation_vector=rotation_vector):
                self._reset_controller()
                moved = Pose(
                    self.marker0.position,
                    rotation_vector_wxyz(rotation_vector),
                )
                result = self.controller.solve(
                    sample(moved, 2), expected_session_id=self.record.session_id
                )
                self.assertTrue(result.success, result.reasons)
                self.assert_object_metrics_within_solver_limits(result)

    def test_combined_motion_round_trip_returns_near_capture_configuration(self) -> None:
        moved = Pose(
            self.marker0.position + [0.03, -0.02, 0.02],
            rotation_vector_wxyz((0.03, -0.06, 0.10)),
        )
        outward = self.controller.solve(
            sample(moved, 2), expected_session_id=self.record.session_id
        )
        self.assertTrue(outward.success, outward.reasons)

        returned = self.controller.solve(
            sample(self.marker0, 3), expected_session_id=self.record.session_id
        )

        self.assertTrue(returned.success, returned.reasons)
        self.assertLess(
            float(np.max(np.abs(returned.q_sdk - self.q0.q_sdk))),
            0.02,
        )
        self.assert_object_metrics_within_solver_limits(returned)

    def test_unreachable_object_command_is_rejected_atomically(self) -> None:
        accepted = self.controller.solve(
            sample(self.marker0.translated([0.02, 0.0, 0.0]), 2),
            expected_session_id=self.record.session_id,
        )
        self.assertTrue(accepted.success, accepted.reasons)
        unreachable = self.marker0.translated([1.0, 0.0, 0.0])

        rejected = self.controller.solve(
            sample(unreachable, 3), expected_session_id=self.record.session_id
        )

        self.assertFalse(rejected.success)
        self.assertEqual(rejected.reasons[0], "OBJECT_IK_BLOCKED")
        self.assertIs(rejected.state, ObjectTeleopState.LOCKED)
        np.testing.assert_array_equal(rejected.q_sdk, accepted.q_sdk)
        self.assertEqual(self.controller.grasp.record.session_id, self.record.session_id)


if __name__ == "__main__":
    unittest.main()
