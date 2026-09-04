from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.geometry import HandPoses, Pose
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


class RecordingGhost:
    def __init__(self) -> None:
        self.configuration = None

    def update_cfg(self, configuration) -> None:
        self.configuration = np.asarray(configuration).copy()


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

    def test_tick_shows_ground_parallel_edges_without_command_controls(self) -> None:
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
            target_palms = self.contact.palms_from_wrists(
                HandPoses(
                    Pose(viewer.target_left.position, viewer.target_left.wxyz),
                    Pose(viewer.target_right.position, viewer.target_right.wxyz),
                )
            )
            left_edge = rotate_vector(
                target_palms.left.wxyz, [0.0, 1.0, 0.0]
            )
            right_edge = rotate_vector(
                target_palms.right.wxyz, [0.0, -1.0, 0.0]
            )
            self.assertAlmostEqual(float(left_edge @ [0.0, 0.0, 1.0]), 0.0)
            self.assertAlmostEqual(float(right_edge @ [0.0, 0.0, 1.0]), 0.0)
            left_x = rotate_vector(target_palms.left.wxyz, [1.0, 0.0, 0.0])
            right_x = rotate_vector(target_palms.right.wxyz, [1.0, 0.0, 0.0])
            np.testing.assert_allclose(left_x, -right_x, atol=1.0e-8)
            self.assertIn("read-only", viewer.mode.value)
            self.assertFalse(hasattr(viewer, "activate"))
            self.assertFalse(hasattr(viewer, "execute"))
            fixed = np.setdiff1d(
                np.arange(31), [18, 19, 20, 21, 25, 26, 27, 28]
            )
            np.testing.assert_array_equal(
                viewer.last_result.q_sdk[fixed], self.q0.q_sdk[fixed]
            )
            np.testing.assert_allclose(
                viewer.last_result.q_sdk[[18, 25]],
                [-math.pi / 3.0, -math.pi / 3.0],
                atol=1.0e-12,
            )
            seed_q = self.q0.q_sdk.copy()
            seed_q[[18, 25]] = -math.pi / 3.0
            seed_wrists = self.ik.forward(seed_q)
            np.testing.assert_allclose(
                viewer.wrist_seed_left.position, seed_wrists.left.position
            )
            np.testing.assert_allclose(
                viewer.wrist_seed_right.position, seed_wrists.right.position
            )
            np.testing.assert_allclose(
                viewer.target_left.position, seed_wrists.left.position
            )
            np.testing.assert_allclose(
                viewer.target_right.position, seed_wrists.right.position
            )
            solved_wrists = self.ik.forward(viewer.last_result.configuration)
            np.testing.assert_allclose(
                viewer.solved_left.position, solved_wrists.left.position
            )
            np.testing.assert_allclose(
                viewer.solved_right.position, solved_wrists.right.position
            )
            self.assertIn("wrist delta max=", viewer.diagnostics.value)
            self.assertIn("HAND ROOT", viewer.frame_legend.value)
            self.assertNotIn("contact", viewer.frame_legend.value.lower())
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

    def test_strict_orientation_residual_still_displays_best_effort_solution(self) -> None:
        measured = np.array(
            [
                -0.0021, -0.0053, -0.5289, 0.0479, -0.0010, 0.0093,
                0.2897, -0.1452, -0.0012, 0.0399, -0.0097, 0.0048,
                0.2905, -0.1448, -0.0021, -0.2920, -0.0025, -0.0074,
                -0.0608, 0.0887, -0.0711, 0.0627, -0.3069, -0.0174,
                -0.0143, -0.1184, 0.0525, 0.1250, 0.0820, -0.0552,
                0.3645,
            ]
        )
        state = LowStateSnapshot(
            measured,
            1.0,
            imu_wxyz=[0.3435, -0.0913, -0.0257, -0.9344],
            imu_rpy=[-0.0150, -0.1894, -2.4356],
        )
        monitor = FakeMonitor(state)
        from igris_pyroki.gui import RealPalmAlignmentViewer
        from igris_pyroki.wrist_orientation import (
            WristOrientationIK,
            WristOrientationSolverConfig,
        )

        strict_ik = WristOrientationIK(
            WristOrientationSolverConfig(max_orientation_error_rad=1.0e-12)
        )
        viewer = RealPalmAlignmentViewer(strict_ik, self.contact, monitor, port=0)
        recording = RecordingGhost()
        viewer.ghost = recording
        try:
            viewer.tick()
            self.assertFalse(viewer.last_result.success)
            self.assertIn("orientation_residual", viewer.last_result.reasons)
            np.testing.assert_allclose(viewer.root.wxyz, state.imu_wxyz)
            self.assertIn("pelvis rpy=(-0.9, -10.9, -139.5) deg", viewer.imu_status.value)
            np.testing.assert_allclose(
                recording.configuration,
                strict_ik.to_pyroki(viewer.last_result.configuration),
            )
            self.assertIn("best effort", viewer.diagnostics.value)
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
