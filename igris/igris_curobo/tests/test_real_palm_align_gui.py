from __future__ import annotations

import math
import unittest

import numpy as np

from igris_ik._rigid import rotate_vector
from igris_ik.geometry import multiply_wxyz
from igris_ik.realtime.gravity import IMU_MOUNT_WXYZ
from igris_ik.realtime.robot_io import RobotState
from tests.cuda import CUDA_AVAILABLE


def _state(q, *, imu_quat=None, seq: int = 1) -> RobotState:
    zeros = np.zeros(31)
    return RobotState(seq, 1.0, None, "test", np.asarray(q), zeros, zeros, imu_quat=imu_quat)


def _imu_quat(pelvis_wxyz, torso_wxyz):
    """The IMU reading a pelvis at ``pelvis_wxyz`` produces with this measured waist angle.

    The site sits on the torso and is mounted +90 deg about y, so the stream carries
    ``pelvis * torso_in_pelvis * mount``; the viewer has to undo both to get the pelvis back.
    """
    return multiply_wxyz(pelvis_wxyz, multiply_wxyz(torso_wxyz, IMU_MOUNT_WXYZ))


class FakeStateSource:
    """Stand-in for :class:`igris_ik.realtime.robot_io.RobotStateSubscriber`."""

    def __init__(self, state: RobotState | None, *, age_s: float = 0.0) -> None:
        self.state = state
        self.last_state = state
        self.age = age_s
        self.receive_count = 0
        self.close_count = 0

    def receive(self) -> RobotState | None:
        self.receive_count += 1
        self.last_state = self.state
        return self.state

    def age_s(self) -> float:
        return self.age

    def close(self) -> None:
        self.close_count += 1


class RecordingGhost:
    def __init__(self) -> None:
        self.configuration = None

    def update_cfg(self, configuration) -> None:
        self.configuration = np.asarray(configuration).copy()


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class RealPalmAlignmentViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik.assets import load_visual_urdf
        from igris_ik.hand_ik import BimanualIK, WristAxisAlignmentIK, WristOrientationIK

        cls.ik = WristAxisAlignmentIK()
        cls.facing_ik = WristOrientationIK()
        cls.approach_ik = BimanualIK()
        cls.q0 = cls.ik.default_configuration()
        cls.urdf = load_visual_urdf()
        cls.torso_wxyz = cls.approach_ik.forward_upper_body(cls.q0).torso.wxyz
        cls.upright_imu = _imu_quat([1.0, 0.0, 0.0, 0.0], cls.torso_wxyz)

    def _viewer(self, source, **kwargs):
        from igris_ik.gui import RealPalmAlignmentViewer

        return RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            source,
            port=0,
            **kwargs,
        )

    def test_tick_shows_ground_parallel_edges_without_command_controls(self) -> None:
        source = FakeStateSource(_state(self.q0.q_sdk, imu_quat=self.upright_imu))
        viewer = self._viewer(source)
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
            from igris_ik.palm_facing import palm_center_poses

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
            self.assertGreaterEqual(source.receive_count, 1)
        finally:
            viewer.close()
        self.assertEqual(source.close_count, 1)

    def test_missing_imu_blocks_ik_preview(self) -> None:
        source = FakeStateSource(_state(self.q0.q_sdk))
        viewer = self._viewer(source)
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

        source = FakeStateSource(_state(self.q0.q_sdk, imu_quat=self.upright_imu))
        viewer = self._viewer(source, lowstate_timeout_s=0.1)
        try:
            viewer.tick()
            self.assertIsNotNone(viewer.last_twist_solution)

            source.age = 0.2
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

            source.age = 0.0
            source.state = _state(
                self.q0.q_sdk, imu_quat=self.upright_imu, seq=2
            )
            viewer.tick()
            self.assertIsNotNone(viewer.last_twist_solution)
            self.assertTrue(viewer.ground_ghost.show_visual)
            self.assertTrue(viewer.palm_target_left.visible)
        finally:
            viewer.close()

    def test_missing_state_reports_unavailable(self) -> None:
        source = FakeStateSource(None, age_s=math.inf)
        viewer = self._viewer(source)
        try:
            viewer.tick()
            self.assertEqual(viewer.diagnostics.value, "reasons=lowstate_unavailable")
            self.assertIsNone(viewer.last_solution)
        finally:
            viewer.close()

    def test_strict_orientation_residual_still_displays_best_effort_solution(self) -> None:
        """Also catches drawing the torso IMU reading as the pelvis orientation."""

        from dataclasses import replace

        from igris_ik.assets import urdf_configuration
        from igris_ik.hand_ik import WRIST_AXIS_CONFIG, WristAxisAlignmentIK
        from igris_ik.realtime.gravity import pelvis_wxyz_from_torso_imu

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
        # a pelvis pitched 10 deg forward, seen through a waist bent ~30 deg
        half = math.radians(10.0) / 2.0
        pelvis = [math.cos(half), 0.0, math.sin(half), 0.0]
        torso_wxyz = self.approach_ik.forward_upper_body(measured).torso.wxyz
        imu_quat = _imu_quat(pelvis, torso_wxyz)
        source = FakeStateSource(_state(measured, imu_quat=imu_quat))
        strict_ik = WristAxisAlignmentIK(
            replace(WRIST_AXIS_CONFIG, max_orientation_error_rad=1.0e-12)
        )
        from igris_ik.gui import RealPalmAlignmentViewer

        viewer = RealPalmAlignmentViewer(
            strict_ik,
            self.facing_ik,
            self.approach_ik,
            source,
            port=0,
        )
        recording = RecordingGhost()
        viewer.ghost = recording
        try:
            viewer.tick()
            self.assertFalse(viewer.last_solution.success)
            self.assertIn("axis_residual", viewer.last_solution.reasons)
            self.assertIsNotNone(viewer.last_facing_solution)
            np.testing.assert_allclose(
                viewer.root.wxyz,
                pelvis_wxyz_from_torso_imu(imu_quat, torso_wxyz),
            )
            self.assertIn("pelvis tilt pitch/roll=(10.0,", viewer.imu_status.value)
            np.testing.assert_allclose(
                recording.configuration,
                urdf_configuration(
                    self.urdf, viewer.last_facing_solution.configuration
                ),
            )
            self.assertIn("best effort", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_approach_is_recomputed_after_slider_or_lowstate_changes(self) -> None:
        """Catches downstream candidates that retain an older LowState input."""

        from igris_ik.assets import urdf_configuration

        source = FakeStateSource(_state(self.q0.q_sdk, imu_quat=self.upright_imu))
        viewer = self._viewer(source, minimum_palm_gap_m=0.1)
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
                urdf_configuration(self.urdf, closed.configuration),
            )
            self.assertIn("ratio=100%", viewer.approach_status.value)
            self.assertIn("target=10.0 cm", viewer.approach_status.value)

            source.state = _state(
                self.q0.q_sdk, imu_quat=self.upright_imu, seq=2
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

        from igris_ik.assets import urdf_configuration
        from igris_ik.palm_facing import palm_center_poses

        source = FakeStateSource(_state(self.q0.q_sdk, imu_quat=self.upright_imu))
        viewer = self._viewer(source, minimum_palm_gap_m=0.1)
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
                urdf_configuration(self.urdf, rotated.configuration),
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
