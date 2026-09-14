from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.robot import LowCmdSnapshot


def make_capture(q: np.ndarray | None = None) -> LowCmdSnapshot:
    base = np.zeros(31) if q is None else np.asarray(q, dtype=np.float64)
    return LowCmdSnapshot(
        q=base,
        dq=np.arange(31, dtype=np.float64) + 10.0,
        tau=np.arange(31, dtype=np.float64) + 20.0,
        kp=np.arange(31, dtype=np.float64) + 30.0,
        kd=np.arange(31, dtype=np.float64) + 40.0,
        kinematic_modes=np.ones(5),
        received_at_s=1.0,
        sequence=5,
    )


class RobotCommandTest(unittest.TestCase):
    def test_only_arm_q_changes_and_frozen_axis_fields_are_exactly_preserved(self) -> None:
        from igris_pyroki.robot import CapturedCommandComposer

        capture = make_capture(np.arange(31, dtype=np.float64) / 100.0)
        composer = CapturedCommandComposer(capture, velocity_limit_rad_s=10.0)
        composer.initial_frame(now_s=2.0)
        target_values = capture.q.copy()
        target_values[ARM_SDK_INDICES] += 0.5
        frame = composer.condition_arm_target(
            RobotConfiguration.from_sdk(target_values), now_s=2.1
        )

        np.testing.assert_array_equal(
            frame.q[FIXED_SDK_INDICES], capture.q[FIXED_SDK_INDICES]
        )
        np.testing.assert_array_equal(
            frame.dq[FIXED_SDK_INDICES], capture.dq[FIXED_SDK_INDICES]
        )
        np.testing.assert_array_equal(
            frame.tau[FIXED_SDK_INDICES], capture.tau[FIXED_SDK_INDICES]
        )
        np.testing.assert_array_equal(frame.kp, capture.kp)
        np.testing.assert_array_equal(frame.kd, capture.kd)
        np.testing.assert_allclose(
            frame.q[ARM_SDK_INDICES], capture.q[ARM_SDK_INDICES] + 0.5
        )
        np.testing.assert_array_equal(frame.dq[ARM_SDK_INDICES], np.zeros(14))
        np.testing.assert_array_equal(frame.tau[ARM_SDK_INDICES], np.zeros(14))

    def test_arm_delta_is_limited_by_elapsed_monotonic_time(self) -> None:
        from igris_pyroki.robot import CapturedCommandComposer

        composer = CapturedCommandComposer(make_capture(), velocity_limit_rad_s=0.5)
        composer.initial_frame(now_s=10.0)
        target = np.zeros(31)
        target[ARM_SDK_INDICES] = 1.0

        first = composer.condition_arm_target(
            RobotConfiguration.from_sdk(target), now_s=10.1
        )
        second = composer.condition_arm_target(
            RobotConfiguration.from_sdk(target), now_s=10.3
        )

        np.testing.assert_allclose(first.q[ARM_SDK_INDICES], 0.05)
        np.testing.assert_allclose(second.q[ARM_SDK_INDICES], 0.15)

    def test_condition_arm_configuration_is_the_public_direct_submission_path(self) -> None:
        from igris_pyroki.robot import CapturedCommandComposer

        capture = make_capture(np.arange(31, dtype=np.float64) / 100.0)
        composer = CapturedCommandComposer(capture, velocity_limit_rad_s=1.0)
        composer.initial_frame(now_s=1.0)
        target = capture.q.copy()
        target[ARM_SDK_INDICES] += 0.02

        frame = composer.condition_arm_configuration(
            RobotConfiguration.from_sdk(target), now_s=1.1
        )

        np.testing.assert_allclose(frame.q[ARM_SDK_INDICES], target[ARM_SDK_INDICES])
        np.testing.assert_array_equal(frame.q[FIXED_SDK_INDICES], capture.q[FIXED_SDK_INDICES])

    def test_freeze_returns_last_conditioned_arm_command(self) -> None:
        from igris_pyroki.robot import CapturedCommandComposer

        composer = CapturedCommandComposer(make_capture(), velocity_limit_rad_s=1.0)
        composer.initial_frame(now_s=1.0)
        target = np.zeros(31)
        target[ARM_SDK_INDICES] = -1.0
        conditioned = composer.condition_arm_target(
            RobotConfiguration.from_sdk(target), now_s=1.2
        )

        frozen = composer.freeze_arms()

        np.testing.assert_array_equal(frozen.q, conditioned.q)
        self.assertIsNot(frozen.q, conditioned.q)

    def test_heartbeat_advances_velocity_limit_clock_without_moving(self) -> None:
        from igris_pyroki.robot import CapturedCommandComposer

        composer = CapturedCommandComposer(make_capture(), velocity_limit_rad_s=0.5)
        initial = composer.initial_frame(now_s=1.0)
        held = composer.heartbeat(now_s=10.0)
        target = np.zeros(31)
        target[ARM_SDK_INDICES] = 1.0

        moved = composer.condition_arm_target(
            RobotConfiguration.from_sdk(target), now_s=10.1
        )

        np.testing.assert_array_equal(held.q, initial.q)
        np.testing.assert_allclose(moved.q[ARM_SDK_INDICES], 0.05)

    def test_rejects_invalid_limit_and_nonmonotonic_time(self) -> None:
        from igris_pyroki.robot import CapturedCommandComposer

        for limit in (0.0, -1.0, float("nan")):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                CapturedCommandComposer(make_capture(), velocity_limit_rad_s=limit)

        composer = CapturedCommandComposer(make_capture(), velocity_limit_rad_s=1.0)
        composer.initial_frame(now_s=2.0)
        with self.assertRaises(ValueError):
            composer.condition_arm_target(
                RobotConfiguration.from_sdk(np.zeros(31)), now_s=1.9
            )


if __name__ == "__main__":
    unittest.main()
