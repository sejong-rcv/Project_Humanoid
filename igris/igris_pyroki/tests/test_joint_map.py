from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.constants import FIXED_SDK_INDICES, URDF_JOINT_NAMES
from igris_pyroki.joint_map import HAND_JOINT_NAMES, IgrisJointMap


class JointMapTest(unittest.TestCase):
    def test_round_trip_changes_only_arms_with_reordered_pyroki_names(self) -> None:
        names = tuple(reversed(URDF_JOINT_NAMES + HAND_JOINT_NAMES))
        mapping = IgrisJointMap.from_pyroki_names(names)
        q_sdk = np.linspace(-0.2, 0.2, 31)
        q_pyroki = mapping.sdk_to_pyroki(q_sdk)
        q_pyroki[mapping.sdk_to_pyroki_indices[15:29]] += 0.1

        actual = mapping.pyroki_to_sdk(q_pyroki, fixed_sdk=q_sdk)

        np.testing.assert_array_equal(
            actual[FIXED_SDK_INDICES], q_sdk[FIXED_SDK_INDICES]
        )
        np.testing.assert_allclose(actual[15:29], q_sdk[15:29] + 0.1)

    def test_missing_duplicate_and_extra_names_are_rejected(self) -> None:
        names = URDF_JOINT_NAMES + HAND_JOINT_NAMES
        with self.assertRaises(ValueError):
            IgrisJointMap.from_pyroki_names(names[:-1])
        with self.assertRaises(ValueError):
            IgrisJointMap.from_pyroki_names(names + (names[0],))
        with self.assertRaises(ValueError):
            IgrisJointMap.from_pyroki_names(names[:-1] + ("unexpected",))


if __name__ == "__main__":
    unittest.main()
