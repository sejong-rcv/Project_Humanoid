from __future__ import annotations

import unittest

import numpy as np

from igris_ik.joint_map import ActiveJointMap


class ActiveJointMapTest(unittest.TestCase):
    def test_round_trip_subset(self) -> None:
        m = ActiveJointMap.from_names(["neck_pitch", "waist_yaw", "l_elbow_pitch"])
        q_sdk = np.arange(31, dtype=np.float64)
        active = m.sdk_to_active(q_sdk)
        np.testing.assert_array_equal(active, [30.0, 0.0, 18.0])
        out = m.active_to_sdk(np.array([-1.0, -2.0, -3.0]), q_sdk)
        self.assertEqual(out[30], -1.0)
        self.assertEqual(out[0], -2.0)
        self.assertEqual(out[18], -3.0)
        self.assertEqual(out[1], 1.0)  # untouched
        self.assertIsNot(out, q_sdk)

    def test_unknown_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ActiveJointMap.from_names(["waist_yaw", "not_a_joint"])
        with self.assertRaises(ValueError):
            ActiveJointMap.from_names(["waist_yaw", "waist_yaw"])


if __name__ == "__main__":
    unittest.main()
