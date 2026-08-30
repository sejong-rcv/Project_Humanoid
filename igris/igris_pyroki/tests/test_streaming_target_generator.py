from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import FIXED_SDK_INDICES
from igris_pyroki.realtime.home import SDK_GUI_HOME_Q
from igris_pyroki.realtime.target_generator import (
    StreamingTargetGenerator,
    TargetGeneratorConfig,
)


class StreamingTargetGeneratorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TargetGeneratorConfig(
            rate_hz=100.0,
            max_arm_velocity_rad_s=0.10,
            max_arm_acceleration_rad_s2=0.50,
            source_stale_s=0.050,
        )
        self.generator = StreamingTargetGenerator(self.config)
        self.home = RobotConfiguration.from_sdk(SDK_GUI_HOME_Q)
        self.generator.reset(self.home, now_ns=0)

    def _accept(self, value: float, *, sequence: int = 1) -> None:
        goal = SDK_GUI_HOME_Q.copy()
        goal[15] += value
        self.generator.accept(
            sequence=sequence,
            received_at_ns=0,
            bridge_age_ns=0,
            goal=RobotConfiguration.from_sdk(goal),
            now_ns=0,
        )

    def test_step_limits_velocity_and_acceleration_at_100_hz(self) -> None:
        self._accept(0.2)

        first = self.generator.step(now_ns=10_000_000)
        second = self.generator.step(now_ns=20_000_000)

        self.assertLessEqual(abs(first.velocity_rad_s[15]), 0.005 + 1.0e-12)
        self.assertLessEqual(
            abs(second.velocity_rad_s[15] - first.velocity_rad_s[15]),
            0.005 + 1.0e-12,
        )
        np.testing.assert_array_equal(
            second.configuration.q_sdk[FIXED_SDK_INDICES],
            SDK_GUI_HOME_Q[FIXED_SDK_INDICES],
        )
        np.testing.assert_array_equal(
            second.velocity_rad_s[FIXED_SDK_INDICES],
            np.zeros(len(FIXED_SDK_INDICES)),
        )

    def test_step_does_not_overshoot_goal_while_respecting_deceleration(self) -> None:
        self._accept(0.00002)

        generated = self.generator.step(now_ns=10_000_000)

        self.assertGreater(generated.configuration.q_sdk[15], 0.0)
        self.assertLessEqual(generated.configuration.q_sdk[15], 0.00002)
        self.assertLessEqual(generated.velocity_rad_s[15], 0.005)
        after = self.generator.step(now_ns=20_000_000)
        self.assertLessEqual(after.configuration.q_sdk[15], 0.00002)
        self.assertLessEqual(
            abs(after.velocity_rad_s[15] - generated.velocity_rad_s[15]),
            0.005 + 1.0e-12,
        )

    def test_reverse_sequence_is_rejected_without_replacing_goal(self) -> None:
        self._accept(0.2, sequence=2)

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self._accept(-0.2, sequence=2)

        self.assertEqual(self.generator.status().last_sequence, 2)
        first = self.generator.step(now_ns=10_000_000)
        self.assertGreater(first.velocity_rad_s[15], 0.0)

    def test_tick_must_advance_by_ten_ms(self) -> None:
        self._accept(0.2)

        with self.assertRaisesRegex(ValueError, "configured rate"):
            self.generator.step(now_ns=9_000_000)

        generated = self.generator.step(now_ns=10_000_000)
        self.assertEqual(generated.generated_at_ns, 10_000_000)

    def test_fifty_ms_source_age_holds_without_starting_motion(self) -> None:
        goal = SDK_GUI_HOME_Q.copy()
        goal[15] += 0.2
        self.generator.accept(
            sequence=1,
            received_at_ns=0,
            bridge_age_ns=50_000_000,
            goal=RobotConfiguration.from_sdk(goal),
            now_ns=0,
        )

        generated = self.generator.step(now_ns=10_000_000)

        self.assertTrue(generated.holding)
        np.testing.assert_array_equal(generated.velocity_rad_s, np.zeros(31))
        np.testing.assert_array_equal(generated.configuration.q_sdk, SDK_GUI_HOME_Q)

    def test_reset_clears_velocity_sequence_and_pending_goal(self) -> None:
        self._accept(0.2)
        self.generator.step(now_ns=10_000_000)

        self.generator.reset(self.home, now_ns=20_000_000)

        status = self.generator.status()
        self.assertIsNone(status.last_sequence)
        self.assertTrue(status.holding)
        self.assertEqual(status.generator_lag_rad, 0.0)
        generated = self.generator.step(now_ns=30_000_000)
        np.testing.assert_array_equal(generated.velocity_rad_s, np.zeros(31))
        self.assertIsNone(generated.source_sequence)

    def test_config_rejects_nonpositive_or_nonfinite_values(self) -> None:
        for field in (
            "rate_hz",
            "max_arm_velocity_rad_s",
            "max_arm_acceleration_rad_s2",
            "source_stale_s",
        ):
            with self.subTest(field=field):
                values = {
                    "rate_hz": 100.0,
                    "max_arm_velocity_rad_s": 0.1,
                    "max_arm_acceleration_rad_s2": 0.5,
                    "source_stale_s": 0.05,
                }
                values[field] = 0.0
                with self.assertRaisesRegex(ValueError, field):
                    TargetGeneratorConfig(**values)


if __name__ == "__main__":
    unittest.main()
