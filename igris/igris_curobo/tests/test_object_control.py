from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import HandPoses, Pose
from igris_ik.object_control import ObjectCentricBimanualIK
from igris_ik.object_pose import (
    ObjectPoseSample,
    ObjectTeleopState,
    RigidBimanualGrasp,
)
from igris_ik.result import SolveResult, WaistAssistDiagnostics
from igris_ik._rigid import relative_pose
from igris_ik.waist_assist import WaistAssistedBimanualIK
from tests.cuda import CUDA_AVAILABLE


IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
CAPTURE_HANDS = HandPoses(
    Pose([0.30, 0.20, 0.40], [1.0, 0.0, 0.0, 0.0]),
    Pose([0.30, -0.20, 0.40], [1.0, 0.0, 0.0, 0.0]),
)


def sample(pose: Pose, sequence: int) -> ObjectPoseSample:
    return ObjectPoseSample(pose, 10.0, 10.01, sequence, True, "viser")


def diagnostics() -> WaistAssistDiagnostics:
    return WaistAssistDiagnostics(
        solve_time_s=0.004,
        left_position_error_m=0.0,
        right_position_error_m=0.0,
        left_orientation_error_rad=0.0,
        right_orientation_error_rad=0.0,
        used_global=False,
    )


class SpyIK:
    def __init__(
        self,
        *,
        success: bool = True,
        actual_left_offset=(0.0, 0.0, 0.0),
        actual_right_rotation_rad: float = 0.0,
    ) -> None:
        self.config = SimpleNamespace(
            max_hand_position_error_m=0.02,
            max_hand_orientation_error_rad=0.10,
        )
        self.success = success
        self.actual_left_offset = np.asarray(actual_left_offset, dtype=np.float64)
        self.actual_right_rotation_rad = float(actual_right_rotation_rad)
        self.calls: list[tuple[RobotConfiguration, HandPoses, float]] = []
        self.capture_configuration = RobotConfiguration.from_sdk(np.zeros(31))
        self.capture_hands = CAPTURE_HANDS
        self._actual_by_key: dict[bytes, HandPoses] = {
            self.capture_configuration.q_sdk.tobytes(): self.capture_hands
        }

    def forward(self, configuration: RobotConfiguration) -> HandPoses:
        return self._actual_by_key[configuration.q_sdk.tobytes()]

    def solve(
        self,
        configuration: RobotConfiguration,
        targets: HandPoses,
        *,
        palm_facing_weight: float,
    ) -> SolveResult:
        self.calls.append((configuration, targets, palm_facing_weight))
        candidate_q = configuration.q_sdk.copy()
        candidate_q[0] = 0.01 * len(self.calls)
        candidate = RobotConfiguration.from_sdk(candidate_q)
        half = self.actual_right_rotation_rad / 2.0
        right_delta = np.asarray([np.cos(half), 0.0, 0.0, np.sin(half)])
        right_wxyz = np.asarray(
            [
                right_delta[0] * targets.right.wxyz[0]
                - right_delta[3] * targets.right.wxyz[3],
                right_delta[0] * targets.right.wxyz[1]
                - right_delta[3] * targets.right.wxyz[2],
                right_delta[0] * targets.right.wxyz[2]
                + right_delta[3] * targets.right.wxyz[1],
                right_delta[0] * targets.right.wxyz[3]
                + right_delta[3] * targets.right.wxyz[0],
            ]
        )
        self._actual_by_key[candidate.q_sdk.tobytes()] = HandPoses(
            Pose(targets.left.position + self.actual_left_offset, targets.left.wxyz),
            Pose(targets.right.position, right_wxyz),
        )
        return SolveResult(
            configuration=candidate,
            success=self.success,
            collision_free=self.success,
            reasons=() if self.success else ("self_collision",),
            diagnostics=diagnostics(),
        )


def locked_controller(
    *,
    success: bool = True,
    actual_left_offset=(0.0, 0.0, 0.0),
    actual_right_rotation_rad: float = 0.0,
    advisory_residuals: bool = False,
) -> tuple[
    ObjectCentricBimanualIK,
    SpyIK,
    ObjectPoseSample,
    ObjectPoseSample,
]:
    spy = SpyIK(
        success=success,
        actual_left_offset=actual_left_offset,
        actual_right_rotation_rad=actual_right_rotation_rad,
    )
    grasp = RigidBimanualGrasp(IDENTITY)
    controller = ObjectCentricBimanualIK(
        spy,
        grasp,
        advisory_residuals=advisory_residuals,
    )
    lock_sample = sample(Pose([0.30, 0.0, 0.40], IDENTITY.wxyz), 1)
    controller.capture(
        lock_sample,
        spy.capture_configuration,
        configuration_id="q-home",
    )
    moved_sample = sample(Pose([0.35, 0.02, 0.42], IDENTITY.wxyz), 2)
    return controller, spy, lock_sample, moved_sample


class ObjectCentricControllerTest(unittest.TestCase):
    def test_locked_object_uses_one_atomic_solve_and_disables_palm_rewrite(self) -> None:
        controller, spy, _, moved_sample = locked_controller(success=True)

        result = controller.solve(moved_sample, expected_session_id=1)

        self.assertTrue(result.success, result.reasons)
        self.assertEqual(len(spy.calls), 1)
        _, targets, palm_weight = spy.calls[0]
        self.assertEqual(palm_weight, 0.0)
        object_pose = controller.grasp.object_pose(moved_sample)
        np.testing.assert_allclose(
            relative_pose(object_pose, targets.left).position,
            controller.grasp.record.object_hands.left.position,
            atol=1e-12,
        )
        self.assertIs(result.configuration, result.candidate_configuration)
        self.assertEqual(result.diagnostics.accepted_count, 1)
        self.assertEqual(result.diagnostics.last_success_object_sequence, 2)

    def test_rejected_candidate_retains_last_accepted_configuration(self) -> None:
        controller, spy, _, moved_sample = locked_controller(success=False)
        captured_q = spy.capture_configuration.q_sdk.copy()

        result = controller.solve(moved_sample, expected_session_id=1)

        self.assertFalse(result.success)
        self.assertEqual(result.reasons, ("OBJECT_IK_BLOCKED", "self_collision"))
        self.assertIs(result.state, ObjectTeleopState.LOCKED)
        np.testing.assert_array_equal(result.configuration.q_sdk, captured_q)
        self.assertIsNotNone(result.candidate_configuration)
        self.assertFalse(
            np.array_equal(result.candidate_configuration.q_sdk, captured_q)
        )
        self.assertEqual(result.diagnostics.accepted_count, 0)
        self.assertEqual(result.diagnostics.rejected_count, 1)
        self.assertEqual(result.diagnostics.last_success_object_sequence, 1)

    def test_reconstructs_object_from_each_actual_hand_and_reports_closure(self) -> None:
        controller, _, _, moved_sample = locked_controller(
            success=True,
            actual_left_offset=(0.01, 0.0, 0.0),
            actual_right_rotation_rad=0.02,
        )

        result = controller.solve(moved_sample, expected_session_id=1)

        self.assertTrue(result.success, result.reasons)
        self.assertAlmostEqual(
            result.diagnostics.left_object_error.position_m, 0.01, places=8
        )
        self.assertAlmostEqual(
            result.diagnostics.right_object_error.orientation_rad, 0.02, places=8
        )
        self.assertGreater(result.diagnostics.closure_error.position_m, 0.009)
        self.assertGreater(result.diagnostics.closure_error.orientation_rad, 0.019)

    def test_tracking_threshold_rejects_entire_candidate(self) -> None:
        controller, spy, _, moved_sample = locked_controller(
            success=True,
            actual_left_offset=(0.03, 0.0, 0.0),
        )

        result = controller.solve(moved_sample, expected_session_id=1)

        self.assertFalse(result.success)
        self.assertIn("object_tracking_residual", result.reasons)
        self.assertIn("bimanual_closure_residual", result.reasons)
        np.testing.assert_array_equal(
            result.configuration.q_sdk, spy.capture_configuration.q_sdk
        )

    def test_advisory_tracking_residual_accepts_atomic_candidate_with_warning(self) -> None:
        controller, spy, _, moved_sample = locked_controller(
            success=True,
            actual_left_offset=(0.03, 0.0, 0.0),
            advisory_residuals=True,
        )

        result = controller.solve(moved_sample, expected_session_id=1)

        self.assertTrue(result.success, result.reasons)
        self.assertEqual(result.reasons, ())
        self.assertIn("object_tracking_residual", result.warnings)
        self.assertIn("bimanual_closure_residual", result.warnings)
        self.assertIs(result.configuration, result.candidate_configuration)
        self.assertFalse(
            np.array_equal(result.configuration.q_sdk, spy.capture_configuration.q_sdk)
        )

    def test_advisory_mode_keeps_self_collision_as_hard_block(self) -> None:
        controller, spy, _, moved_sample = locked_controller(
            success=False,
            advisory_residuals=True,
        )

        result = controller.solve(moved_sample, expected_session_id=1)

        self.assertFalse(result.success)
        self.assertEqual(result.reasons, ("OBJECT_IK_BLOCKED", "self_collision"))
        self.assertEqual(result.warnings, ())
        np.testing.assert_array_equal(
            result.configuration.q_sdk, spy.capture_configuration.q_sdk
        )

    def test_out_of_order_sample_faults_without_calling_ik(self) -> None:
        controller, spy, lock_sample, _ = locked_controller()

        result = controller.solve(lock_sample, expected_session_id=1)

        self.assertFalse(result.success)
        self.assertEqual(
            result.reasons,
            ("FAULT_LOCKED", "out_of_order_object_pose"),
        )
        self.assertIs(result.state, ObjectTeleopState.FAULT_LOCKED)
        self.assertEqual(spy.calls, [])

    def test_session_mismatch_faults_without_consuming_object_sample(self) -> None:
        controller, spy, _, moved_sample = locked_controller()

        result = controller.solve(moved_sample, expected_session_id=99)

        self.assertFalse(result.success)
        self.assertEqual(
            result.reasons,
            ("FAULT_LOCKED", "grasp_session_mismatch"),
        )
        self.assertIs(result.state, ObjectTeleopState.FAULT_LOCKED)
        self.assertEqual(spy.calls, [])

    def test_unlock_requires_a_new_capture(self) -> None:
        controller, _, _, moved_sample = locked_controller()

        controller.unlock()
        result = controller.solve(moved_sample)

        self.assertFalse(result.success)
        self.assertEqual(result.reasons, ("OBJECT_NOT_LOCKED",))
        self.assertIs(result.state, ObjectTeleopState.UNLOCKED)


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class ObjectCentricRealSolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = WaistAssistedBimanualIK()
        cls.ik.warmup(cls.ik.default_configuration())

    def test_small_rigid_object_translation_is_tracked_by_both_hands(self) -> None:
        ik = self.ik
        ik.reset()
        q0 = ik.default_configuration()
        grasp = RigidBimanualGrasp(IDENTITY)
        controller = ObjectCentricBimanualIK(ik, grasp)
        marker0 = grasp.place_marker_between_hands(ik.forward(q0))
        controller.capture(sample(marker0, 1), q0, configuration_id="default")
        marker1 = marker0.translated([0.05, 0.0, 0.02])

        result = controller.solve(sample(marker1, 2), expected_session_id=1)

        self.assertTrue(result.success, result.reasons)
        self.assertLess(result.diagnostics.left_object_error.position_m, 1e-3)
        self.assertLess(result.diagnostics.right_object_error.position_m, 1e-3)
        self.assertLess(result.diagnostics.closure_error.position_m, 1e-3)


if __name__ == "__main__":
    unittest.main()
