import unittest

import numpy as np

from igris_core import (
    ARM_INDICES,
    FIXED_WITH_ARMS_ACTIVE_INDICES,
    JOINT_COUNT,
    SDK_JOINT_NAMES,
    URDF_JOINT_NAMES,
    CommandFrame,
    LowCmdSnapshot,
    joint_indices,
)


class ContractTests(unittest.TestCase):
    def test_joint_layout_is_complete_unique_and_partitioned(self):
        self.assertEqual(JOINT_COUNT, 31)
        self.assertEqual(len(SDK_JOINT_NAMES), JOINT_COUNT)
        self.assertEqual(len(URDF_JOINT_NAMES), JOINT_COUNT)
        self.assertEqual(len(set(SDK_JOINT_NAMES)), JOINT_COUNT)
        self.assertEqual(len(set(URDF_JOINT_NAMES)), JOINT_COUNT)
        self.assertEqual(
            tuple(sorted(ARM_INDICES + FIXED_WITH_ARMS_ACTIVE_INDICES)),
            tuple(range(31)),
        )
        self.assertEqual(joint_indices("arms"), ARM_INDICES)
        with self.assertRaisesRegex(ValueError, "unknown joint group"):
            joint_indices("all_the_things")

    def test_command_records_own_read_only_finite_arrays(self):
        source = np.arange(31, dtype=np.float64)
        frame = CommandFrame(source, source, source, source + 1, source + 1)
        source[:] = -1
        self.assertEqual(frame.q.tolist(), list(range(31)))
        self.assertFalse(frame.q.flags.writeable)

        snapshot = LowCmdSnapshot(
            frame.q,
            frame.dq,
            frame.tau,
            frame.kp,
            frame.kd,
            [1] * 5,
            1.0,
            7,
        )
        self.assertEqual(snapshot.sequence, 7)
        self.assertEqual(snapshot.kinematic_modes.tolist(), [1] * 5)

    def test_contracts_reject_wrong_axis_count(self):
        with self.assertRaisesRegex(ValueError, "31 finite"):
            CommandFrame(
                [0.0] * 30,
                [0.0] * 31,
                [0.0] * 31,
                [1.0] * 31,
                [1.0] * 31,
            )


if __name__ == "__main__":
    unittest.main()
