from __future__ import annotations

import unittest

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_ik.geometry import HandPoses, Pose
from igris_ik.result import HandIKDiagnostics, IKResult
from igris_ik.robot.trajectory import ProfileSpec, TrajectoryLimits
from igris_ik.robot.trajectory_planner import (
    BimanualTrajectoryPlanner,
    PlanFailure,
)
from igris_ik.workspace import WorkspaceResult


CAPTURE_CONFIGURATION = RobotConfiguration.from_sdk(np.zeros(31))
CAPTURE_HANDS = HandPoses(
    left=Pose([0.4, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
    right=Pose([0.4, -0.2, 0.3], [1.0, 0.0, 0.0, 0.0]),
)
PROFILE_SPEC = ProfileSpec.translation(
    left_delta_m=(0.01, 0.0, 0.0),
    right_delta_m=(0.01, 0.0, 0.0),
    duration_s=0.1,
    cycles=1,
)


def diagnostics(
    *, position: float = 0.001, orientation: float = 0.01
) -> HandIKDiagnostics:
    return HandIKDiagnostics(
        solve_time_s=0.001,
        left_position_error_m=position,
        right_position_error_m=position,
        left_orientation_error_rad=orientation,
        right_orientation_error_rad=orientation,
        used_global=False,
    )


def without_diagnostics() -> IKResult:
    # SolveResult rejects None diagnostics at construction, so bypass the frozen
    # dataclass to reach the planner's missing-diagnostics guard.
    result = IKResult(CAPTURE_CONFIGURATION, True, True, (), diagnostics())
    object.__setattr__(result, "diagnostics", None)
    return result


class AcceptAllWorkspace:
    def __init__(self) -> None:
        self.calls = 0

    def check(self, left: Pose, right: Pose) -> WorkspaceResult:
        self.calls += 1
        return WorkspaceResult(True, (), 0.3, 0.3)


class SequentialIK:
    sdk_limits = (np.full(31, -2.0), np.full(31, 2.0))

    def __init__(self) -> None:
        self.seeds: list[np.ndarray] = []
        self.calls = 0

    def solve(self, seed: RobotConfiguration, left: Pose, right: Pose) -> IKResult:
        del left, right
        self.seeds.append(seed.q_sdk.copy())
        self.calls += 1
        q = seed.q_sdk.copy()
        q[ARM_SDK_INDICES] += 0.001
        return IKResult(
            RobotConfiguration.from_sdk(q), True, True, (), diagnostics()
        )


class TrajectoryPlannerTest(unittest.TestCase):
    def test_plan_uses_previous_solution_as_next_seed(self) -> None:
        ik = SequentialIK()
        planned = BimanualTrajectoryPlanner(ik, AcceptAllWorkspace()).plan(
            CAPTURE_CONFIGURATION,
            CAPTURE_HANDS,
            PROFILE_SPEC,
            TrajectoryLimits(max_joint_velocity_rad_s=0.11),
        )

        self.assertEqual(planned.command.full_q[:, ARM_SDK_INDICES].shape[1], 14)
        np.testing.assert_allclose(
            planned.command.full_q[-1, ARM_SDK_INDICES],
            0.001 * planned.command.full_q.shape[0],
        )
        np.testing.assert_array_equal(ik.seeds[1], planned.command.full_q[0])
        np.testing.assert_array_equal(
            planned.command.full_q[:, FIXED_SDK_INDICES],
            np.zeros((planned.command.full_q.shape[0], len(FIXED_SDK_INDICES))),
        )

    def test_one_invalid_sample_rejects_the_entire_plan(self) -> None:
        class ResidualFailureIK(SequentialIK):
            def solve(self, seed, left, right):  # type: ignore[no-untyped-def]
                result = super().solve(seed, left, right)
                if self.calls == 8:
                    return IKResult(
                        result.configuration,
                        True,
                        True,
                        (),
                        diagnostics(position=0.02),
                    )
                return result

        with self.assertRaises(PlanFailure) as caught:
            BimanualTrajectoryPlanner(
                ResidualFailureIK(), AcceptAllWorkspace()
            ).plan(
                CAPTURE_CONFIGURATION,
                CAPTURE_HANDS,
                PROFILE_SPEC,
                TrajectoryLimits(),
            )

        self.assertEqual(caught.exception.sample_index, 7)
        self.assertEqual(caught.exception.reasons, ("position_residual",))

    def test_workspace_rejection_happens_before_ik(self) -> None:
        class RejectWorkspace:
            def check(self, left, right):  # type: ignore[no-untyped-def]
                return WorkspaceResult(
                    False, ("left_workspace_x_max",), 0.3, 0.3
                )

        ik = SequentialIK()
        with self.assertRaises(PlanFailure) as caught:
            BimanualTrajectoryPlanner(ik, RejectWorkspace()).plan(
                CAPTURE_CONFIGURATION,
                CAPTURE_HANDS,
                PROFILE_SPEC,
                TrajectoryLimits(),
            )
        self.assertEqual(ik.calls, 0)
        self.assertEqual(caught.exception.sample_index, 0)
        self.assertEqual(caught.exception.reasons, ("left_workspace_x_max",))

    def test_solver_joint_diagnostics_and_collision_failures_are_specific(self) -> None:
        cases = (
            (IKResult(CAPTURE_CONFIGURATION, False, True, ("solver_invalid",), diagnostics()), "solver_invalid"),
            (without_diagnostics(), "missing_diagnostics"),
            (IKResult(CAPTURE_CONFIGURATION, True, True, (), diagnostics(orientation=0.2)), "orientation_residual"),
            # cuRobo diagnostics carry no collision distance: collision_free is the whole gate.
            (IKResult(CAPTURE_CONFIGURATION, True, False, (), diagnostics()), "collision"),
        )

        for result, reason in cases:
            with self.subTest(reason=reason):
                class ConstantIK:
                    sdk_limits = (np.full(31, -2.0), np.full(31, 2.0))

                    def solve(self, seed, left, right):  # type: ignore[no-untyped-def]
                        return result

                with self.assertRaises(PlanFailure) as caught:
                    BimanualTrajectoryPlanner(
                        ConstantIK(), AcceptAllWorkspace()
                    ).plan(
                        CAPTURE_CONFIGURATION,
                        CAPTURE_HANDS,
                        PROFILE_SPEC,
                        TrajectoryLimits(),
                    )
                self.assertEqual(caught.exception.reasons, (reason,))

        class LimitIK(SequentialIK):
            sdk_limits = (np.full(31, -0.0005), np.full(31, 0.0005))

        with self.assertRaises(PlanFailure) as caught:
            BimanualTrajectoryPlanner(LimitIK(), AcceptAllWorkspace()).plan(
                CAPTURE_CONFIGURATION,
                CAPTURE_HANDS,
                PROFILE_SPEC,
                TrajectoryLimits(),
            )
        self.assertEqual(caught.exception.reasons, ("joint_limit",))

    def test_global_time_scaling_regenerates_and_resolves_from_capture(self) -> None:
        class PoseMappedIK:
            sdk_limits = (np.full(31, -2.0), np.full(31, 2.0))

            def __init__(self) -> None:
                self.zero_seed_calls = 0

            def solve(self, seed, left, right):  # type: ignore[no-untyped-def]
                if np.array_equal(seed.q_sdk, CAPTURE_CONFIGURATION.q_sdk):
                    self.zero_seed_calls += 1
                q = CAPTURE_CONFIGURATION.q_sdk.copy()
                q[ARM_SDK_INDICES] = 10.0 * (left.position[0] - 0.4)
                return IKResult(
                    RobotConfiguration.from_sdk(q), True, True, (), diagnostics()
                )

        ik = PoseMappedIK()
        spec = ProfileSpec.symmetric_translation(
            axis="x", amplitude_m=0.05, duration_s=1.0, cycles=1
        )
        planned = BimanualTrajectoryPlanner(ik, AcceptAllWorkspace()).plan(
            CAPTURE_CONFIGURATION,
            CAPTURE_HANDS,
            spec,
            TrajectoryLimits(max_joint_velocity_rad_s=0.20),
        )

        self.assertGreater(planned.time_scale, 1.0)
        self.assertGreaterEqual(ik.zero_seed_calls, 2)
        self.assertLessEqual(planned.command.max_joint_velocity_rad_s, 0.20 + 1e-9)
        self.assertLessEqual(planned.command.max_joint_acceleration_rad_s2, 0.50 + 1e-9)

    def test_progress_is_monotonic_and_outputs_are_immutable(self) -> None:
        updates: list[tuple[int, int]] = []
        planned = BimanualTrajectoryPlanner(
            SequentialIK(), AcceptAllWorkspace()
        ).plan(
            CAPTURE_CONFIGURATION,
            CAPTURE_HANDS,
            PROFILE_SPEC,
            TrajectoryLimits(max_joint_velocity_rad_s=0.11),
            progress=lambda completed, total: updates.append((completed, total)),
        )

        self.assertTrue(updates)
        self.assertEqual([value[0] for value in updates], sorted(value[0] for value in updates))
        self.assertTrue(all(completed <= total for completed, total in updates))
        with self.assertRaises(ValueError):
            planned.command.full_q[0, 0] = 1.0

    def test_four_iterations_that_cannot_reduce_velocity_fail_atomically(self) -> None:
        with self.assertRaises(PlanFailure) as caught:
            BimanualTrajectoryPlanner(
                SequentialIK(), AcceptAllWorkspace()
            ).plan(
                CAPTURE_CONFIGURATION,
                CAPTURE_HANDS,
                PROFILE_SPEC,
                TrajectoryLimits(max_joint_velocity_rad_s=0.05),
            )

        self.assertEqual(caught.exception.sample_index, -1)
        self.assertEqual(caught.exception.reasons, ("time_scaling_failed",))


if __name__ == "__main__":
    unittest.main()
