from __future__ import annotations

import math
import unittest

import numpy as np

from igris_pyroki._rigid import rotate_vector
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


class FakeClock:
    def __init__(self, now_s: float) -> None:
        self.now_s = now_s

    def __call__(self) -> float:
        return self.now_s


class RealPalmAlignmentViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_pyroki.solver import BimanualIK
        from igris_pyroki.wrist_orientation import (
            WristAxisAlignmentIK,
            WristOrientationIK,
        )

        cls.ik = WristAxisAlignmentIK()
        cls.facing_ik = WristOrientationIK()
        cls.approach_ik = BimanualIK()
        cls.q0 = cls.ik.default_configuration()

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
            self.ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            clock=lambda: monitor.state.received_at_s,
        )
        try:
            viewer.tick()
            self.assertIsNotNone(viewer.last_solution)
            self.assertIsNotNone(viewer.last_facing_solution)
            self.assertIsNotNone(viewer.last_approach_solution)
            self.assertIsNotNone(viewer.last_twist_solution)
            self.assertIs(
                viewer.last_result,
                viewer.last_facing_solution.ik_result,
            )
            for removed in (
                "wrist_seed_left",
                "wrist_seed_right",
                "target_left",
                "target_right",
                "solved_left",
                "solved_right",
                "facing_target_left",
                "facing_target_right",
                "facing_solved_left",
                "facing_solved_right",
            ):
                self.assertFalse(hasattr(viewer, removed))
            measured_hands = self.ik.forward(self.q0)
            np.testing.assert_allclose(
                viewer.hand_root_left.position,
                measured_hands.left.position,
            )
            np.testing.assert_allclose(
                viewer.hand_root_left.wxyz,
                measured_hands.left.wxyz,
            )
            self.assertIn("read-only", viewer.mode.value)
            self.assertFalse(hasattr(viewer, "activate"))
            self.assertFalse(hasattr(viewer, "execute"))
            fixed = np.setdiff1d(
                np.arange(31), [18, 19, 20, 21, 25, 26, 27, 28]
            )
            np.testing.assert_array_equal(
                viewer.last_facing_solution.q_sdk[fixed], self.q0.q_sdk[fixed]
            )
            np.testing.assert_allclose(
                viewer.last_result.q_sdk[[18, 25]],
                [-math.pi / 3.0, -math.pi / 3.0],
                atol=1.0e-12,
            )
            from igris_pyroki.palm_facing import palm_center_poses

            final_targets = palm_center_poses(
                viewer.last_twist_solution.target_hands
            )
            for frame, center in (
                (viewer.palm_target_left, final_targets.left),
                (viewer.palm_target_right, final_targets.right),
            ):
                np.testing.assert_allclose(frame.position, center.position)
                np.testing.assert_allclose(frame.wxyz, center.wxyz)
            for frame, hand in (
                (viewer.palm_solved_left, viewer.last_twist_solution.solved_hands.left),
                (viewer.palm_solved_right, viewer.last_twist_solution.solved_hands.right),
            ):
                expected_offset = rotate_vector(hand.wxyz, [0.0, 0.0, 0.125])
                np.testing.assert_allclose(
                    frame.position,
                    hand.position + expected_offset,
                    atol=1.0e-7,
                )
            self.assertIn("wrist delta max=", viewer.diagnostics.value)
            self.assertIn("palm L/R=", viewer.diagnostics.value)
            self.assertIn("HAND ROOT current", viewer.frame_legend.value)
            self.assertIn("Palm center target", viewer.frame_legend.value)
            self.assertIn("Palm center solved", viewer.frame_legend.value)
            self.assertIn("rotation axis=L -Y/R +Y", viewer.frame_legend.value)
            self.assertEqual(viewer.approach_ratio.value, 0.0)
            self.assertIn("10.0 cm", viewer.approach_status.value)
            self.assertEqual(viewer.palm_rotation_deg.value, 0.0)
            self.assertIn("angle=0.0 deg", viewer.palm_rotation_status.value)
        finally:
            viewer.close()
        self.assertEqual(monitor.close_count, 1)

    def test_missing_imu_blocks_ik_preview(self) -> None:
        state = LowStateSnapshot(self.q0.q_sdk, 1.0)
        monitor = FakeMonitor(state)
        from igris_pyroki.gui import RealPalmAlignmentViewer

        viewer = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            clock=lambda: monitor.state.received_at_s,
        )
        try:
            viewer.tick()
            self.assertIn("imu_unavailable", viewer.diagnostics.value)
            self.assertIsNone(viewer.last_solution)
            self.assertFalse(viewer.ground_ghost.show_visual)
            self.assertFalse(viewer.palm_target_left.visible)
        finally:
            viewer.close()

    def test_stale_lowstate_hides_and_invalidates_ik_candidates(self) -> None:
        """Catches presenting an old robot sample as a valid IK preview."""

        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        monitor = FakeMonitor(state)
        clock = FakeClock(1.0)
        from igris_pyroki.gui import RealPalmAlignmentViewer

        viewer = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            lowstate_timeout_s=0.1,
            clock=clock,
        )
        try:
            viewer.tick()
            self.assertIsNotNone(viewer.last_twist_solution)

            clock.now_s = 1.2
            viewer.tick()

            self.assertEqual(viewer.diagnostics.value, "reasons=lowstate_stale")
            self.assertIn("age=0.200 s", viewer.imu_status.value)
            self.assertIsNone(viewer.last_solution)
            self.assertIsNone(viewer.last_facing_solution)
            self.assertIsNone(viewer.last_approach_solution)
            self.assertIsNone(viewer.last_twist_solution)
            self.assertFalse(viewer.ground_ghost.show_visual)
            self.assertFalse(viewer.ghost.show_visual)
            self.assertFalse(viewer.approach_ghost.show_visual)
            self.assertFalse(viewer.rotation_ghost.show_visual)
            self.assertFalse(viewer.palm_target_left.visible)
            self.assertFalse(viewer.palm_solved_right.visible)

            clock.now_s = 1.3
            monitor.state = LowStateSnapshot(
                self.q0.q_sdk,
                1.3,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
                imu_rpy=[0.0, 0.0, 0.0],
            )
            viewer.tick()
            self.assertIsNotNone(viewer.last_twist_solution)
            self.assertTrue(viewer.ground_ghost.show_visual)
            self.assertTrue(viewer.palm_target_left.visible)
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
            WristAxisAlignmentIK,
            WristOrientationSolverConfig,
        )

        strict_ik = WristAxisAlignmentIK(
            WristOrientationSolverConfig(max_orientation_error_rad=1.0e-12)
        )
        viewer = RealPalmAlignmentViewer(
            strict_ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            clock=lambda: monitor.state.received_at_s,
        )
        recording = RecordingGhost()
        viewer.ghost = recording
        try:
            viewer.tick()
            self.assertFalse(viewer.last_solution.success)
            self.assertIn("axis_residual", viewer.last_solution.reasons)
            self.assertIsNotNone(viewer.last_facing_solution)
            np.testing.assert_allclose(viewer.root.wxyz, state.imu_wxyz)
            self.assertIn("pelvis rpy=(-0.9, -10.9, -139.5) deg", viewer.imu_status.value)
            np.testing.assert_allclose(
                recording.configuration,
                self.facing_ik.to_pyroki(
                    viewer.last_facing_solution.configuration
                ),
            )
            self.assertIn("best effort", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_approach_is_recomputed_after_slider_or_lowstate_changes(self) -> None:
        """Catches downstream candidates that retain an older LowState input."""

        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        monitor = FakeMonitor(state)
        from igris_pyroki.gui import RealPalmAlignmentViewer

        viewer = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            minimum_palm_gap_m=0.1,
            clock=lambda: monitor.state.received_at_s,
        )
        recording = RecordingGhost()
        viewer.approach_ghost = recording
        try:
            viewer.tick()
            zero_result = viewer.last_approach_solution
            self.assertIsNotNone(zero_result)
            viewer.tick()
            self.assertIs(viewer.last_approach_solution, zero_result)

            viewer.approach_ratio.value = 100.0
            viewer.tick()
            closed = viewer.last_approach_solution
            self.assertIsNot(closed, zero_result)
            self.assertAlmostEqual(closed.approach_ratio, 1.0)
            self.assertAlmostEqual(closed.target_gap_m, 0.1)
            self.assertLess(closed.target_gap_m, closed.initial_gap_m)
            np.testing.assert_allclose(
                recording.configuration,
                self.approach_ik.to_pyroki(closed.configuration),
            )
            self.assertIn("ratio=100%", viewer.approach_status.value)
            self.assertIn("target=10.0 cm", viewer.approach_status.value)

            monitor.state = LowStateSnapshot(
                self.q0.q_sdk,
                2.0,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
                imu_rpy=[0.0, 0.0, 0.0],
            )
            viewer.tick()
            self.assertIsNot(viewer.last_approach_solution, closed)
            self.assertIs(
                viewer.last_approach_solution.facing_solution,
                viewer.last_facing_solution,
            )
            self.assertIs(
                viewer.last_twist_solution.approach_solution,
                viewer.last_approach_solution,
            )
        finally:
            viewer.close()

    def test_rotation_recomputes_after_its_or_approach_slider_changes(self) -> None:
        """Catches stale rotation candidates and per-tick IK recomputation."""

        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        monitor = FakeMonitor(state)
        from igris_pyroki.gui import RealPalmAlignmentViewer
        from igris_pyroki.palm_facing import palm_center_poses

        viewer = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            minimum_palm_gap_m=0.1,
            clock=lambda: monitor.state.received_at_s,
        )
        recording = RecordingGhost()
        viewer.rotation_ghost = recording
        try:
            viewer.tick()
            zero = viewer.last_twist_solution
            self.assertIsNotNone(zero)
            viewer.tick()
            self.assertIs(viewer.last_twist_solution, zero)

            viewer.palm_rotation_deg.value = 20.0
            viewer.tick()
            rotated = viewer.last_twist_solution
            self.assertIsNot(rotated, zero)
            self.assertAlmostEqual(rotated.twist_angle_rad, math.radians(20.0))
            source_centers = palm_center_poses(
                viewer.last_approach_solution.solved_hands
            )
            target_centers = palm_center_poses(rotated.target_hands)
            np.testing.assert_allclose(
                target_centers.left.position, source_centers.left.position, atol=1e-12
            )
            np.testing.assert_allclose(
                target_centers.right.position,
                source_centers.right.position,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                recording.configuration,
                self.approach_ik.to_pyroki(rotated.configuration),
            )
            self.assertIn("angle=20.0 deg", viewer.palm_rotation_status.value)

            viewer.approach_ratio.value = 50.0
            viewer.tick()
            self.assertIsNot(viewer.last_twist_solution, rotated)
            self.assertIs(
                viewer.last_twist_solution.approach_solution,
                viewer.last_approach_solution,
            )
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
