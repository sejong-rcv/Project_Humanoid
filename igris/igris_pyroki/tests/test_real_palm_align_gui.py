from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.palm_contact import (
    PalmContactConfig,
    PalmContactModel,
    rcv_friction_clamp_frames,
)
from igris_pyroki.robot import LowStateSnapshot


class FakeMonitor:
    def __init__(self, state: LowStateSnapshot) -> None:
        self.state = state
        self.close_count = 0

    def latest_lowstate(self) -> LowStateSnapshot:
        return self.state

    def close(self) -> None:
        self.close_count += 1


class RealPalmAlignmentViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_pyroki.wrist_orientation import WristOrientationIK

        cls.ik = WristOrientationIK()
        cls.q0 = cls.ik.default_configuration()
        frames = rcv_friction_clamp_frames(
            cls.ik.robot, cls.ik.to_pyroki(cls.q0)
        )
        cls.contact = PalmContactModel(
            PalmContactConfig.for_igris_rcv_box(
                (0.30, 0.20, 0.15), wrist_palms=frames.poses
            )
        )

    def test_tick_shows_ground_parallel_targets_without_command_controls(self) -> None:
        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        monitor = FakeMonitor(state)
        from igris_pyroki.gui import RealPalmAlignmentViewer

        viewer = RealPalmAlignmentViewer(
            self.ik, self.contact, monitor, port=0
        )
        try:
            viewer.tick()
            left_z = rotate_vector(viewer.target_left.wxyz, [0.0, 0.0, 1.0])
            right_z = rotate_vector(viewer.target_right.wxyz, [0.0, 0.0, 1.0])
            self.assertAlmostEqual(float(left_z @ [0.0, 0.0, 1.0]), 0.0)
            self.assertAlmostEqual(float(right_z @ [0.0, 0.0, 1.0]), 0.0)
            np.testing.assert_allclose(left_z, right_z, atol=1.0e-8)
            left_x = rotate_vector(viewer.target_left.wxyz, [1.0, 0.0, 0.0])
            right_x = rotate_vector(viewer.target_right.wxyz, [1.0, 0.0, 0.0])
            np.testing.assert_allclose(left_x, -right_x, atol=1.0e-8)
            self.assertIn("read-only", viewer.mode.value)
            self.assertFalse(hasattr(viewer, "activate"))
            self.assertFalse(hasattr(viewer, "execute"))
            fixed = np.setdiff1d(
                np.arange(31), [19, 20, 21, 26, 27, 28]
            )
            np.testing.assert_array_equal(
                viewer.last_result.q_sdk[fixed], self.q0.q_sdk[fixed]
            )
        finally:
            viewer.close()
        self.assertEqual(monitor.close_count, 1)

    def test_missing_imu_blocks_ik_preview(self) -> None:
        state = LowStateSnapshot(self.q0.q_sdk, 1.0)
        monitor = FakeMonitor(state)
        from igris_pyroki.gui import RealPalmAlignmentViewer

        viewer = RealPalmAlignmentViewer(
            self.ik, self.contact, monitor, port=0
        )
        try:
            viewer.tick()
            self.assertIn("imu_unavailable", viewer.diagnostics.value)
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
