from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import URDF_JOINT_NAMES


class RobotConfigurationTest(unittest.TestCase):
    def test_sdk_and_named_forms_round_trip_as_owned_read_only_values(self) -> None:
        values = np.linspace(-0.3, 0.3, 31)
        configuration = RobotConfiguration.from_sdk(values)
        values[:] = 99.0

        self.assertFalse(configuration.q_sdk.flags.writeable)
        named = configuration.to_dict()
        self.assertEqual(tuple(named), URDF_JOINT_NAMES)
        np.testing.assert_array_equal(
            RobotConfiguration.from_dict(named).q_sdk, configuration.q_sdk
        )

    def test_malformed_sdk_and_named_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            RobotConfiguration.from_sdk(np.zeros(30))
        with self.assertRaises(ValueError):
            RobotConfiguration.from_sdk(np.full(31, np.nan))
        with self.assertRaises(ValueError):
            RobotConfiguration.from_sdk([False] * 31)
        with self.assertRaises(ValueError):
            RobotConfiguration.from_dict({URDF_JOINT_NAMES[0]: 0.0})

    def test_arm_views_have_seven_axes_and_do_not_alias(self) -> None:
        configuration = RobotConfiguration.from_sdk(np.arange(31, dtype=np.float64))
        np.testing.assert_array_equal(configuration.left_arm_q, np.arange(15, 22))
        np.testing.assert_array_equal(configuration.right_arm_q, np.arange(22, 29))
        self.assertFalse(configuration.left_arm_q.flags.writeable)
        self.assertFalse(configuration.right_arm_q.flags.writeable)


if __name__ == "__main__":
    unittest.main()
