from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.realtime.home import (
    SDK_GUI_HOME_Q,
    HomeDetectorConfig,
    HomeState,
    RobotHomeDetector,
)
from igris_pyroki.robot.types import LowStateSnapshot


class RobotHomeDetectorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = HomeDetectorConfig(
            position_tolerance_rad=0.03,
            max_velocity_rad_s=0.02,
            settle_duration_s=0.5,
            capture_duration_s=0.5,
        )

    def test_nominal_home_matches_sdk_gui_source(self) -> None:
        expected = np.zeros(31)
        expected[16] = 0.4
        expected[23] = -0.4

        np.testing.assert_array_equal(SDK_GUI_HOME_Q, expected)
        self.assertFalse(SDK_GUI_HOME_Q.flags.writeable)

    def test_capture_requires_continuous_home_and_stability_windows(self) -> None:
        detector = RobotHomeDetector(self.config)

        for index in range(11):
            detector.observe(LowStateSnapshot(SDK_GUI_HOME_Q, index * 0.1))

        status = detector.status()
        self.assertIs(status.state, HomeState.HOME_READY)
        self.assertGreaterEqual(status.stable_duration_s, 0.5)
        neutral = detector.capture()
        np.testing.assert_allclose(neutral.q_sdk, SDK_GUI_HOME_Q)
        self.assertFalse(neutral.q_sdk.flags.writeable)
        self.assertIs(detector.status().state, HomeState.ROBOT_NEUTRAL_CAPTURED)

    def test_axis_outside_tolerance_is_not_home(self) -> None:
        detector = RobotHomeDetector(self.config)
        outside = SDK_GUI_HOME_Q.copy()
        outside[3] += 0.031

        status = detector.observe(LowStateSnapshot(outside, 0.0))

        self.assertIs(status.state, HomeState.NOT_HOME)
        self.assertAlmostEqual(status.max_position_error_rad, 0.031)

    def test_fast_finite_difference_is_home_moving(self) -> None:
        detector = RobotHomeDetector(self.config)
        detector.observe(LowStateSnapshot(SDK_GUI_HOME_Q, 0.0))
        moving = SDK_GUI_HOME_Q.copy()
        moving[15] += 0.01

        status = detector.observe(LowStateSnapshot(moving, 0.1))

        self.assertIs(status.state, HomeState.HOME_MOVING)
        self.assertAlmostEqual(status.max_velocity_rad_s, 0.1)
        self.assertEqual(status.stable_duration_s, 0.0)

    def test_timestamp_reversal_is_rejected_without_mutating_status(self) -> None:
        detector = RobotHomeDetector(self.config)
        before = detector.observe(LowStateSnapshot(SDK_GUI_HOME_Q, 1.0))

        with self.assertRaisesRegex(ValueError, "timestamps must increase"):
            detector.observe(LowStateSnapshot(SDK_GUI_HOME_Q, 1.0))

        self.assertEqual(detector.status(), before)

    def test_capture_before_ready_raises(self) -> None:
        detector = RobotHomeDetector(self.config)
        detector.observe(LowStateSnapshot(SDK_GUI_HOME_Q, 0.0))

        with self.assertRaisesRegex(RuntimeError, "Home is not stable"):
            detector.capture()

    def test_motion_after_capture_invalidates_neutral(self) -> None:
        detector = RobotHomeDetector(self.config)
        for index in range(6):
            detector.observe(LowStateSnapshot(SDK_GUI_HOME_Q, index * 0.1))
        detector.capture()
        moving = SDK_GUI_HOME_Q.copy()
        moving[15] += 0.01

        status = detector.observe(LowStateSnapshot(moving, 0.6))

        self.assertIs(status.state, HomeState.HOME_MOVING)
        self.assertIsNone(status.neutral)

    def test_capture_averages_measured_window_not_nominal_home(self) -> None:
        detector = RobotHomeDetector(self.config)
        measured = SDK_GUI_HOME_Q.copy()
        measured[15] += 0.005
        for index in range(6):
            detector.observe(LowStateSnapshot(measured, index * 0.1))

        neutral = detector.capture()

        self.assertAlmostEqual(neutral.q_sdk[15], 0.005)

    def test_configuration_requires_positive_finite_limits(self) -> None:
        for field in (
            "position_tolerance_rad",
            "max_velocity_rad_s",
            "settle_duration_s",
            "capture_duration_s",
        ):
            with self.subTest(field=field):
                values = {
                    "position_tolerance_rad": 0.03,
                    "max_velocity_rad_s": 0.02,
                    "settle_duration_s": 0.5,
                    "capture_duration_s": 0.5,
                }
                values[field] = 0.0
                with self.assertRaisesRegex(ValueError, field):
                    HomeDetectorConfig(**values)


if __name__ == "__main__":
    unittest.main()
