from __future__ import annotations

import math
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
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
        self.update_count = 0

    def update_cfg(self, configuration) -> None:
        self.configuration = np.asarray(configuration).copy()
        self.update_count += 1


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

    def test_mesh_coverage_tracks_pending_edits_without_applying_to_ik(self):
        from igris_pyroki.gui import RealPalmAlignmentViewer
        from igris_pyroki.gui.collision_review import MeshCoverageOverlay
        from igris_pyroki.collision_editor import CollisionEnvelope
        state = LowStateSnapshot(self.q0.q_sdk, 1.0, imu_wxyz=[1, 0, 0, 0])
        viewer = RealPalmAlignmentViewer(self.ik, self.facing_ik, self.approach_ik,
            FakeMonitor(state), port=0, clock=lambda: 1.0, view_mode='collision_editor')
        try:
            overlay = MeshCoverageOverlay(viewer)
            viewer.tick()
            overlay.refresh(self.q0)
            self.assertGreater(overlay.stats['torso']['uncovered'], 0)
            active = viewer.approach_ik.collision_spheres
            viewer.collision_envelope = CollisionEnvelope.from_pyroki({
                link: {'centers': [[0, 0, 0]], 'radii': [1.]}
                for link in ('torso', 'l_upper_arm', 'r_upper_arm')})
            viewer._rebuild_collision_sphere_handles()
            overlay.refresh(self.q0)
            self.assertEqual(overlay.stats['torso']['uncovered'], 0)
            self.assertEqual(viewer.approach_ik.collision_spheres, active)
            for sid in viewer.collision_envelope.sphere_ids('torso'):
                viewer.collision_envelope.delete_sphere(sid)
            viewer._rebuild_collision_sphere_handles()
            overlay.refresh(self.q0)
            self.assertGreater(overlay.stats['torso']['uncovered'], 0)
        finally:
            viewer.close()

    def test_unchanged_ticks_do_not_resubmit_robot_configurations(self) -> None:
        from igris_pyroki.gui import RealPalmAlignmentViewer
        monitor = FakeMonitor(LowStateSnapshot(self.q0.q_sdk, 1.0,
                              imu_wxyz=[1, 0, 0, 0]))
        viewer = RealPalmAlignmentViewer(self.ik, self.facing_ik, self.approach_ik,
            monitor, port=0, clock=lambda: monitor.state.received_at_s)
        try:
            viewer.tick()
            for name in ('actual', 'ground_ghost', 'ghost'):
                setattr(viewer, name, RecordingGhost())
            viewer.tick()
            viewer.tick()
            for name in ('actual', 'ground_ghost', 'ghost'):
                self.assertEqual(getattr(viewer, name).update_count, 1, name)
            # New measured joints must still render; the frozen ghost stays fixed.
            measured = self.q0.q_sdk.copy()
            measured[18] += 0.01
            monitor.state = LowStateSnapshot(measured, 2.0, imu_wxyz=[1, 0, 0, 0])
            viewer.tick()
            self.assertEqual(viewer.actual.update_count, 2)
            np.testing.assert_array_equal(viewer.actual.configuration, self.ik.to_pyroki(measured))
            self.assertEqual(viewer.ghost.update_count, 1)
        finally:
            viewer.close()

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
            self.assertIn("route=direct", viewer.approach_status.value)
            self.assertTrue(hasattr(viewer, "detour_ghost"))
            self.assertFalse(viewer.detour_ghost.show_visual)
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

    def test_elbow_seed_toggle_uses_measured_elbows(self) -> None:
        """Catches the free-elbow experiment still forcing -60 degrees."""

        measured = self.q0.q_sdk.copy()
        measured[[18, 25]] = [-0.40, -0.55]
        state = LowStateSnapshot(
            measured,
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
            fixed_approach = viewer.last_approach_solution
            np.testing.assert_allclose(
                viewer.last_solution.seed_configuration.q_sdk[[18, 25]],
                [-math.pi / 3.0, -math.pi / 3.0],
                atol=1.0e-12,
            )

            viewer.force_elbow_seed.value = False
            viewer.tick()

            np.testing.assert_allclose(
                viewer.last_solution.seed_configuration.q_sdk[[18, 25]],
                [-0.40, -0.55],
                atol=1.0e-12,
            )
            self.assertIsNot(viewer.last_approach_solution, fixed_approach)
            self.assertIn("measured/free", viewer.elbow_status.value)
            self.assertIn("final", viewer.elbow_status.value)
        finally:
            viewer.close()

    def test_adjustable_left_and_right_elbow_seeds_drive_ground_alignment(self) -> None:
        """Changing either slider must change the corresponding IK seed."""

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
            viewer.left_elbow_seed_deg.value = -35.0
            viewer.right_elbow_seed_deg.value = -95.0
            viewer.tick()

            np.testing.assert_allclose(
                viewer.last_solution.seed_configuration.q_sdk[[18, 25]],
                np.radians([-35.0, -95.0]),
                atol=1.0e-12,
            )
            self.assertIn("custom", viewer.elbow_status.value)
            self.assertIn("-35.0/-95.0 deg", viewer.elbow_status.value)
        finally:
            viewer.close()

    def test_alignment_and_collision_editor_modes_have_separate_gui_folders(self) -> None:
        """Each URL must expose only the controls assigned to that workflow."""

        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        from igris_pyroki.gui import RealPalmAlignmentViewer

        alignment = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            FakeMonitor(state),
            port=0,
            view_mode="alignment",
            clock=lambda: state.received_at_s,
        )
        editor = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            FakeMonitor(state),
            port=0,
            view_mode="collision_editor",
            clock=lambda: state.received_at_s,
        )
        try:
            self.assertTrue(alignment.alignment_folder.visible)
            self.assertFalse(alignment.collision_editor_folder.visible)
            self.assertFalse(editor.alignment_folder.visible)
            self.assertTrue(editor.collision_editor_folder.visible)
        finally:
            alignment.close()
            editor.close()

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

    def test_approach_recomputes_on_slider_or_capture_not_new_packets(self) -> None:
        """Both synchronous and background modes use explicit capture boundaries."""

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

            viewer.approach_ratio.value = 50.0
            viewer.tick()
            closed = viewer.last_approach_solution
            self.assertIsNot(closed, zero_result)
            self.assertAlmostEqual(closed.approach_ratio, 0.5)
            self.assertAlmostEqual(
                closed.target_gap_m,
                0.5 * (closed.initial_gap_m + 0.1),
            )
            self.assertLess(closed.target_gap_m, closed.initial_gap_m)
            np.testing.assert_allclose(
                recording.configuration,
                self.approach_ik.to_pyroki(closed.configuration),
            )
            self.assertIn("requested=50%", viewer.approach_status.value)
            self.assertIn("planned=50%", viewer.approach_status.value)

            monitor.state = LowStateSnapshot(
                self.q0.q_sdk,
                2.0,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
                imu_rpy=[0.0, 0.0, 0.0],
            )
            viewer.tick()
            self.assertIs(viewer.last_approach_solution, closed)
            viewer.request_plan_capture()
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

    def test_approach_collision_blocks_candidate_at_last_safe_configuration(self) -> None:
        """Catches displaying a colliding 100% approach as the active ghost."""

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
            viewer.approach_ratio.value = 100.0
            viewer.tick()

            self.assertIsNone(viewer.last_approach_solution)
            self.assertIsNone(viewer.last_twist_solution)
            self.assertIn("COLLISION_BLOCKED", viewer.approach_status.value)
            self.assertIn("clearance=", viewer.approach_status.value)
            self.assertIn("approach_collision_blocked", viewer.palm_rotation_status.value)
            safe_q = self.approach_ik.mapping.pyroki_to_sdk(
                recording.configuration,
                fixed_sdk=self.q0.q_sdk,
            )
            self.assertGreaterEqual(
                self.approach_ik.minimum_self_collision_distance(safe_q),
                self.approach_ik.config.collision_margin_m,
            )
        finally:
            viewer.close()

    def test_approach_uses_visible_elbow_out_waypoint_when_direct_path_blocks(self) -> None:
        """Catches hiding or bypassing the collision-aware detour waypoint."""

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
        try:
            viewer.tick()
            viewer.approach_ratio.value = 60.0
            viewer.tick()

            self.assertIsNotNone(viewer.last_approach_solution)
            self.assertIsNotNone(viewer.last_approach_route)
            self.assertEqual(viewer.last_approach_route.mode, "detour")
            self.assertIsNotNone(
                viewer.last_approach_route.waypoint_configuration
            )
            self.assertTrue(viewer.detour_ghost.show_visual)
            self.assertIn("route=detour", viewer.approach_status.value)
            self.assertIn("elbow out=", viewer.approach_status.value)
        finally:
            viewer.close()

    def test_background_planner_previews_only_completed_safe_ratio(self) -> None:
        """Catches blocking on requested IK or previewing an unfinished ratio."""

        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        monitor = FakeMonitor(state)
        from igris_pyroki.background_approach import BackgroundApproachSnapshot
        from igris_pyroki.gui import RealPalmAlignmentViewer
        from igris_pyroki.palm_approach import (
            solve_collision_aware_palm_approach,
        )
        from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms

        facing = solve_ground_aligned_facing_palms(
            self.ik,
            self.facing_ik,
            self.q0,
            [1.0, 0.0, 0.0, 0.0],
        )
        route = solve_collision_aware_palm_approach(
            self.approach_ik,
            facing,
            approach_ratio=0.5,
            minimum_gap_m=0.1,
        )
        preview_configuration = facing.configuration

        class CompletedHalfPlanner:
            def __init__(self) -> None:
                self.requested = 0.0

            def rebuild(
                self,
                _anchor,
                *,
                initial_configuration,
                requested_ratio=0.0,
            ):
                self.requested = requested_ratio
                return 1

            def request(self, requested_ratio):
                self.requested = requested_ratio

            def snapshot(self):
                return BackgroundApproachSnapshot(
                    generation=1,
                    requested_ratio=self.requested,
                    planned_ratio=0.5,
                    previewed_ratio=0.5,
                    preview_route=route,
                    preview_configuration=preview_configuration,
                    trajectory=None,
                    safe_max_ratio=0.5,
                    blocked_ratio=None,
                    completed_count=11,
                    pending_count=10,
                    planning=True,
                    last_error=None,
                )

            def close(self):
                return None

        viewer = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            minimum_palm_gap_m=0.1,
            background_planner=CompletedHalfPlanner(),
            approach_precompute_lookahead_ratio=1.0,
            clock=lambda: monitor.state.received_at_s,
        )
        recording = RecordingGhost()
        viewer.approach_ghost = recording
        try:
            viewer.approach_ratio.value = 60.0
            viewer.tick()

            np.testing.assert_allclose(
                viewer.last_approach_solution.q_sdk,
                preview_configuration.q_sdk,
            )
            np.testing.assert_allclose(
                recording.configuration,
                self.approach_ik.to_pyroki(preview_configuration),
            )
            self.assertIn("requested=60%", viewer.approach_status.value)
            self.assertIn("planned=50%", viewer.approach_status.value)
            self.assertIn("previewed=50%", viewer.approach_status.value)
            self.assertIn("background=running", viewer.approach_status.value)
        finally:
            viewer.close()

    def test_owned_background_worker_is_warmed_before_planning(self) -> None:
        """The first captured-state solve must not pay the JAX compile cost."""

        from unittest.mock import patch

        from igris_pyroki.gui import RealPalmAlignmentViewer

        monitor = FakeMonitor(
            LowStateSnapshot(
                self.q0.q_sdk,
                1.0,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
                imu_rpy=[0.0, 0.0, 0.0],
            )
        )
        from igris_pyroki.solver import BimanualIK

        with patch.object(BimanualIK, "warmup", autospec=True) as warmup:
            viewer = RealPalmAlignmentViewer(
                self.ik,
                self.facing_ik,
                self.approach_ik,
                monitor,
                port=0,
                enable_background_planning=True,
            )
        try:
            warmup.assert_called_once()
            self.assertIsNot(warmup.call_args.args[0], self.approach_ik)
            np.testing.assert_array_equal(
                warmup.call_args.args[1].q_sdk,
                viewer._background_approach_ik.default_configuration().q_sdk,
            )
        finally:
            viewer.close()

    def test_packets_do_not_rebuild_or_rebase_captured_background_plan(self) -> None:
        """Fresh packets update measured only; explicit capture changes the plan."""

        from igris_pyroki.background_approach import BackgroundApproachSnapshot
        from igris_pyroki.gui import RealPalmAlignmentViewer

        clock = FakeClock(1.0)
        monitor = FakeMonitor(
            LowStateSnapshot(
                self.q0.q_sdk,
                1.0,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
                imu_rpy=[0.0, 0.0, 0.0],
            )
        )

        class RecordingPlanner:
            def __init__(self) -> None:
                self.rebuild_count = 0
                self.requested = 0.0

            def rebuild(
                self,
                _anchor,
                *,
                initial_configuration,
                requested_ratio=0.0,
            ):
                self.rebuild_count += 1
                self.requested = requested_ratio
                return self.rebuild_count

            def request(self, requested_ratio):
                self.requested = requested_ratio

            def snapshot(self):
                return BackgroundApproachSnapshot(
                    generation=self.rebuild_count,
                    requested_ratio=self.requested,
                    planned_ratio=0.0,
                    previewed_ratio=0.0,
                    preview_route=None,
                    preview_configuration=self_configuration,
                    trajectory=None,
                    safe_max_ratio=0.0,
                    blocked_ratio=None,
                    completed_count=0,
                    pending_count=1,
                    planning=True,
                    last_error=None,
                )

            def close(self):
                return None

        self_configuration = self.q0
        planner = RecordingPlanner()
        viewer = RealPalmAlignmentViewer(
            self.ik,
            self.facing_ik,
            self.approach_ik,
            monitor,
            port=0,
            background_planner=planner,
            clock=clock,
        )
        try:
            viewer.tick()
            self.assertEqual(planner.rebuild_count, 1)
            facing = viewer.last_facing_solution
            measured_display = RecordingGhost()
            viewer.actual = measured_display

            clock.now_s = 1.05
            changed_q = self.q0.q_sdk.copy()
            changed_q[15] += 0.05
            monitor.state = LowStateSnapshot(
                changed_q,
                1.05,
                imu_wxyz=[math.cos(0.1), 0.0, 0.0, math.sin(0.1)],
                imu_rpy=[0.0, 0.0, 0.2],
            )
            viewer.tick()
            self.assertEqual(planner.rebuild_count, 1)
            self.assertIs(viewer.last_facing_solution, facing)
            np.testing.assert_allclose(measured_display.configuration, self.ik.to_pyroki(changed_q))
            np.testing.assert_allclose(viewer.measured_root.wxyz, monitor.state.imu_wxyz)
            np.testing.assert_allclose(viewer.root.wxyz, [1, 0, 0, 0])

            # Slider edits replan against the captured source, not new telemetry.
            viewer.left_elbow_seed_deg.value = -75
            viewer.tick()
            self.assertEqual(planner.rebuild_count, 2)
            np.testing.assert_array_equal(viewer._planning_state.q_joint, self.q0.q_sdk)
            self.assertAlmostEqual(viewer.last_facing_solution.q_sdk[18], math.radians(-75))
            np.testing.assert_allclose(viewer.root.wxyz, [1, 0, 0, 0])

            viewer.request_plan_capture()
            viewer.tick()
            self.assertEqual(planner.rebuild_count, 3)
            np.testing.assert_array_equal(viewer._planning_state.q_joint, changed_q)
            np.testing.assert_allclose(viewer.root.wxyz, monitor.state.imu_wxyz)

            clock.now_s = 1.2
            viewer.tick()
            self.assertEqual(viewer.diagnostics.value, "reasons=lowstate_stale")
            captured = viewer._planning_state

            monitor.state = LowStateSnapshot(
                self.q0.q_sdk,
                1.2,
                imu_wxyz=[1.0, 0.0, 0.0, 0.0],
                imu_rpy=[0.0, 0.0, 0.0],
            )
            viewer.tick()
            self.assertEqual(planner.rebuild_count, 4)
            self.assertIs(viewer._planning_state, captured)
            np.testing.assert_allclose(viewer.root.wxyz, captured.imu_wxyz)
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

            viewer.palm_rotation_deg.value = 10.0
            viewer.tick()
            rotated = viewer.last_twist_solution
            self.assertIsNot(rotated, zero)
            self.assertAlmostEqual(rotated.twist_angle_rad, math.radians(10.0))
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
            self.assertIn("angle=10.0 deg", viewer.palm_rotation_status.value)

            viewer.approach_ratio.value = 10.0
            viewer.tick()
            self.assertIsNot(viewer.last_twist_solution, rotated)
            self.assertIs(
                viewer.last_twist_solution.approach_solution,
                viewer.last_approach_solution,
            )
        finally:
            viewer.close()

    def test_rotation_collision_blocks_candidate_at_last_safe_configuration(self) -> None:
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
        viewer.rotation_ghost = recording
        try:
            viewer.tick()
            viewer.palm_rotation_deg.value = 20.0
            viewer.tick()

            self.assertIsNone(viewer.last_twist_solution)
            self.assertIn("COLLISION_BLOCKED", viewer.palm_rotation_status.value)
            self.assertIn("clearance=", viewer.palm_rotation_status.value)
            safe_q = self.approach_ik.mapping.pyroki_to_sdk(
                recording.configuration,
                fixed_sdk=self.q0.q_sdk,
            )
            self.assertGreaterEqual(
                self.approach_ik.minimum_self_collision_distance(safe_q),
                self.approach_ik.config.collision_margin_m,
            )
        finally:
            viewer.close()

    def test_collision_sphere_overlay_follows_the_final_candidate(self) -> None:
        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        monitor = FakeMonitor(state)
        from igris_pyroki.gui import RealPalmAlignmentViewer
        from igris_pyroki.solver import COLLISION_SPHERES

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
            expected_count = sum(
                len(value["radii"])
                for value in COLLISION_SPHERES.values()
            )
            self.assertEqual(len(viewer.collision_spheres), expected_count)
            self.assertTrue(viewer.show_collision_spheres.value)
            final_q = self.approach_ik.to_pyroki(
                viewer.last_twist_solution.configuration
            )
            fk = np.asarray(
                self.approach_ik.robot.forward_kinematics(final_q)
            )
            for handle, sphere_id in viewer.collision_spheres:
                self.assertTrue(handle.visible)
                self.assertTrue(np.all(np.isfinite(handle.position)))
                sphere = viewer.collision_envelope.sphere(sphere_id)
                link_name = sphere.link_name
                center = sphere.center
                link_pose = fk[
                    self.approach_ik.robot.links.names.index(link_name)
                ]
                expected_position = link_pose[4:] + rotate_vector(
                    link_pose[:4], center
                )
                np.testing.assert_allclose(
                    handle.position,
                    expected_position,
                    atol=1.0e-9,
                )

            viewer.show_collision_spheres.value = False
            self.assertTrue(
                all(
                    not handle.visible
                    for handle, _sphere_id in viewer.collision_spheres
                )
            )
        finally:
            viewer.close()

    def test_collision_editor_previews_capsule_without_placing_spheres(self) -> None:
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
            before = len(viewer.collision_envelope.sphere_ids())
            viewer.collision_link.value = "l_upper_arm"
            viewer.collision_shape.value = "Capsule"
            viewer.collision_gizmo.position = (0.01, -0.02, -0.15)
            viewer.collision_gizmo.wxyz = (1.0, 0.0, 0.0, 0.0)
            viewer.collision_radius.value = 0.02
            viewer.collision_capsule_length.value = 0.08

            viewer._refresh_collision_primitive_preview()

            self.assertEqual(len(viewer.collision_envelope.sphere_ids()), before)
            self.assertEqual(viewer.collision_preview.shape_kind, "Capsule")
            self.assertGreater(len(viewer.collision_preview.centers), 1)
            self.assertEqual(
                len(viewer.collision_preview_spheres),
                len(viewer.collision_preview.centers),
            )
            self.assertIn("preview ready", viewer.collision_editor_status.value)
        finally:
            viewer.close()

    def test_collision_editor_position_fields_update_preview_not_selected_sphere(self) -> None:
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
            self.assertFalse(
                viewer.collision_gizmo.depth_test,
                "collision gizmo is embedded inside the robot mesh and must render on top",
            )
            self.assertGreaterEqual(viewer.collision_gizmo.scale, 0.15)
            selected = int(viewer.collision_sphere.value)
            original = viewer.collision_envelope.sphere(selected)
            viewer.collision_center_x.value = 0.03
            viewer.collision_center_y.value = 0.04
            viewer.collision_center_z.value = -0.12
            viewer.collision_radius.value = 0.047

            viewer._update_collision_preview_from_fields()

            self.assertEqual(viewer.collision_envelope.sphere(selected), original)
            np.testing.assert_allclose(
                viewer.collision_preview.centers[0], [0.03, 0.04, -0.12]
            )
            np.testing.assert_allclose(
                viewer.collision_gizmo.position, [0.03, 0.04, -0.12]
            )
            self.assertAlmostEqual(viewer.collision_preview.radii[0], 0.047)
            self.assertIn("preview ready", viewer.collision_editor_status.value)

            viewer.show_robot_meshes.value = False
            viewer._set_robot_mesh_visibility()
            self.assertFalse(viewer.actual.show_visual)
            self.assertFalse(viewer.ground_ghost.show_visual)
            self.assertFalse(viewer.ghost.show_visual)
            self.assertFalse(viewer.approach_ghost.show_visual)
            self.assertFalse(viewer.rotation_ghost.show_visual)
        finally:
            viewer.close()

    def test_collision_editor_places_and_deletes_a_whole_primitive_group(self) -> None:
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
            before = len(viewer.collision_envelope.sphere_ids())
            viewer.collision_link.value = "l_hip_frame"
            viewer.collision_shape.value = "Box fill"
            viewer.collision_radius.value = 0.05
            viewer.collision_box_x.value = 0.1
            viewer.collision_box_y.value = 0.1
            viewer.collision_box_z.value = 0.1
            viewer._refresh_collision_primitive_preview()

            group_id = viewer._place_collision_primitive()
            group = viewer.collision_envelope.group(group_id)

            self.assertEqual(group.shape_kind, "Box fill")
            self.assertEqual(group.link_name, "l_hip_frame")
            self.assertEqual(len(group.sphere_ids), 8)
            self.assertEqual(
                len(viewer.collision_envelope.sphere_ids()), before + 8
            )
            self.assertTrue(
                viewer.collision_group.value.startswith(
                    f"{group_id} | l_hip_frame | Box fill | 8"
                )
            )

            viewer._delete_editor_group()

            self.assertEqual(len(viewer.collision_envelope.sphere_ids()), before)
            self.assertNotIn(group_id, viewer.collision_envelope.group_ids())
            self.assertIn("deleted group", viewer.collision_editor_status.value)
        finally:
            viewer.close()

    def test_collision_preview_rebuild_waits_for_inflight_position_update(self) -> None:
        """Catches removing a Viser handle while tick() is updating it."""

        from igris_pyroki.collision_editor import (
            CollisionEnvelope,
            CollisionPrimitive,
        )
        from igris_pyroki.gui import RealPalmAlignmentViewer

        entered_position_update = threading.Event()
        release_position_update = threading.Event()
        removed = threading.Event()

        class BlockingHandle:
            def __init__(self) -> None:
                self.removed = False
                self.visible = True
                self._position = np.zeros(3)

            @property
            def position(self):
                return self._position

            @position.setter
            def position(self, value) -> None:
                entered_position_update.set()
                release_position_update.wait(timeout=1.0)
                if self.removed:
                    raise RuntimeError("position update on removed handle")
                self._position = np.asarray(value)

            def remove(self) -> None:
                self.removed = True
                removed.set()

        class PassiveHandle:
            def __init__(self) -> None:
                self.position = np.zeros(3)
                self.visible = True

            def remove(self) -> None:
                return None

        class FakeApproachIK:
            robot = SimpleNamespace(
                links=SimpleNamespace(names=("pelvis",)),
                forward_kinematics=lambda _q: np.asarray(
                    [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
                ),
            )

            @staticmethod
            def to_pyroki(_configuration):
                return np.zeros(1)

        viewer = RealPalmAlignmentViewer.__new__(RealPalmAlignmentViewer)
        viewer._collision_editor_lock = threading.RLock()
        viewer._last_collision_configuration = np.zeros(1)
        viewer.approach_ik = FakeApproachIK()
        viewer.collision_envelope = CollisionEnvelope()
        viewer.collision_preview = CollisionPrimitive.sphere(
            "pelvis", center=[0.0, 0.0, 0.0], radius_m=0.04
        )
        blocking_handle = BlockingHandle()
        viewer.collision_spheres = []
        viewer.collision_preview_spheres = [(blocking_handle, 0)]
        viewer.collision_link = SimpleNamespace(value="pelvis")
        viewer.collision_link_frame = SimpleNamespace(wxyz=None, position=None)
        viewer.show_collision_spheres = SimpleNamespace(value=True)
        viewer._candidates_visible = True
        viewer.server = SimpleNamespace(
            scene=SimpleNamespace(
                add_icosphere=lambda *_args, **_kwargs: PassiveHandle()
            )
        )
        errors: list[Exception] = []

        def update_positions() -> None:
            try:
                viewer._update_collision_spheres(np.zeros(1))
            except Exception as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        update_thread = threading.Thread(target=update_positions)
        rebuild_thread = threading.Thread(
            target=viewer._rebuild_collision_preview_handles
        )
        update_thread.start()
        self.assertTrue(entered_position_update.wait(timeout=1.0))
        rebuild_thread.start()
        removed_before_release = removed.wait(timeout=0.1)
        release_position_update.set()
        update_thread.join(timeout=1.0)
        rebuild_thread.join(timeout=1.0)

        self.assertFalse(removed_before_release)
        self.assertEqual(errors, [])
        self.assertFalse(update_thread.is_alive())
        self.assertFalse(rebuild_thread.is_alive())

    def test_collision_editor_apply_and_save_use_the_edited_model(self) -> None:
        state = LowStateSnapshot(
            self.q0.q_sdk,
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_rpy=[0.0, 0.0, 0.0],
        )
        monitor = FakeMonitor(state)
        original = self.approach_ik.collision_spheres
        from igris_pyroki.collision_editor import CollisionEnvelope
        from igris_pyroki.gui import RealPalmAlignmentViewer

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "edited_collision.json"
            viewer = RealPalmAlignmentViewer(
                self.ik,
                self.facing_ik,
                self.approach_ik,
                monitor,
                port=0,
                collision_output_path=output,
                clock=lambda: monitor.state.received_at_s,
            )
            try:
                first_id = viewer.collision_envelope.sphere_ids()[0]
                viewer.collision_envelope.update_sphere(first_id, radius_m=0.061)

                viewer._apply_collision_envelope()
                saved = viewer._save_collision_envelope()

                expected = viewer.collision_envelope.to_pyroki()
                self.assertEqual(self.approach_ik.collision_spheres, expected)
                self.assertEqual(saved, output.resolve())
                self.assertEqual(CollisionEnvelope.load_json(saved).to_pyroki(), expected)
                self.assertIn("saved", viewer.collision_editor_status.value)
            finally:
                self.approach_ik.replace_collision_spheres(original)
                viewer.close()


if __name__ == "__main__":
    unittest.main()
