from __future__ import annotations

import os
import socket
import subprocess
import sys
import unittest

import numpy as np


class GuiContractTest(unittest.TestCase):
    def test_gui_module_exposes_standalone_viewer(self) -> None:
        from igris_pyroki.gui import (
            BimanualIKViewer,
            ObjectCentricIKViewer,
            RealtimeBenchmarkViewer,
            VRNeutralViewer,
        )

        self.assertTrue(callable(BimanualIKViewer))
        self.assertTrue(callable(ObjectCentricIKViewer))
        self.assertTrue(callable(RealtimeBenchmarkViewer))
        self.assertTrue(callable(VRNeutralViewer))

    def test_realtime_viewer_updates_reference_ghost_targets_and_diagnostics(self) -> None:
        from igris_pyroki import GmrTrajectory, RealtimeUpperBodyIK
        from igris_pyroki.gui import RealtimeBenchmarkViewer
        from igris_pyroki.realtime.types import TrackerSample
        from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult

        ik = RealtimeUpperBodyIK()
        q0 = ik.default_configuration()
        trajectory = GmrTrajectory(
            fps=1.0,
            root_pos=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
            dof_pos=np.tile(q0.q_sdk, (2, 1)),
        )
        sample = TrackerSample(1, 1.0, 0.5, ik.forward(q0), q0)
        result = UpperBodyIKResult(
            q0,
            True,
            True,
            (),
            UpperBodyDiagnostics(0.012, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.01),
        )
        viewer = RealtimeBenchmarkViewer(ik, trajectory, port=0, deadline_ms=16.67)
        try:
            viewer.update(sample, result)
            np.testing.assert_allclose(viewer.root.position, [0.5, 0.0, 0.0])
            self.assertEqual(viewer.status.value, "SOLVED")
            self.assertIn("solve=12.0 ms", viewer.diagnostics.value)
            self.assertIn("sequence=1", viewer.stream.value)
        finally:
            viewer.close()

    def test_realtime_benchmark_cli_exposes_viser_options(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import vr_realtime_benchmark; vr_realtime_benchmark()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--viser", completed.stdout)
        self.assertIn("--port", completed.stdout)

    def test_real_robot_cli_help_is_sdk_independent_and_safety_explicit(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import real_robot_viser; real_robot_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for option in (
            "--domain-id",
            "--namespace",
            "--imu-mount-rpy-deg",
            "--enable-lowcmd",
            "--lowstate-timeout-s",
            "--stream-echo-timeout-s",
            "--source-quiet-period-s",
            "--publisher-warmup-s",
            "--arm-velocity-limit-rad-s",
            "--capture-position-tolerance-rad",
            "--max-deadline-miss-delta",
            "--deadline-miss-window-s",
            "--trajectory-rate-hz",
            "--arm-acceleration-limit-rad-s2",
            "--plan-position-residual-m",
            "--plan-orientation-residual-rad",
            "--return-tolerance-rad",
            "--experiment-log-dir",
        ):
            self.assertIn(option, completed.stdout)
        self.assertIn("monitor-only", completed.stdout)
        self.assertIn("default: 100", completed.stdout)
        self.assertNotIn("--imu-topic", completed.stdout)
        self.assertIn("LowState IMU", completed.stdout)
        self.assertRegex(
            completed.stdout,
            r"default: \(0\.0,\s+90\.0, 0\.0\)",
        )

    def test_real_robot_preflight_help_is_explicitly_read_only(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import real_robot_preflight; real_robot_preflight()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("read-only", completed.stdout.lower())
        self.assertIn("--duration-s", completed.stdout)
        self.assertIn("--domain-id", completed.stdout)
        self.assertIn("--namespace", completed.stdout)
        self.assertIn("--allow-static-sequence", completed.stdout)
        self.assertNotIn("--enable-lowcmd", completed.stdout)

    def test_command_enabled_cli_rejects_unvalidated_publish_rate_before_sdk_import(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import real_robot_viser; real_robot_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--enable-lowcmd", "--rate-hz", "250"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("deferred until sensor integration", completed.stderr)

    def test_core_import_does_not_import_gui_module(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = (
            "import sys, igris_pyroki; "
            "assert 'igris_pyroki.gui.viser_app' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)

    def test_viewer_solves_default_targets_and_closes(self) -> None:
        from igris_pyroki import BimanualIK
        from igris_pyroki.gui import BimanualIKViewer

        ik = BimanualIK()
        viewer = BimanualIKViewer(ik, ik.default_configuration(), port=0)
        try:
            result = viewer.solve_once()
            self.assertTrue(result.success, result.reasons)
        finally:
            viewer.close()

    def test_waist_assisted_viewer_solves_and_reports_assistance(self) -> None:
        import igris_pyroki.gui as gui
        from igris_pyroki import WaistAssistedBimanualIK

        viewer_type = getattr(gui, "WaistAssistedIKViewer", None)
        self.assertIsNotNone(
            viewer_type, "WaistAssistedIKViewer must be publicly exported"
        )
        ik = WaistAssistedBimanualIK()
        viewer = viewer_type(ik, ik.default_configuration(), port=0)
        try:
            result = viewer.solve_once()
            self.assertTrue(result.success, result.reasons)
            self.assertIn("reach=", viewer.diagnostics.value)
            self.assertIn("pitch assist=", viewer.diagnostics.value)
            self.assertIn("waist yaw=", viewer.diagnostics.value)
            self.assertIn("waist pitch=", viewer.diagnostics.value)
            self.assertIn("palm weight=", viewer.diagnostics.value)
            self.assertIn("palm normal angle=", viewer.diagnostics.value)
            self.assertIn("finger alignment=", viewer.diagnostics.value)
            self.assertIn("hand separation=", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_waist_assisted_viewer_ramps_palm_facing_weight(self) -> None:
        from igris_pyroki import WaistAssistedBimanualIK
        from igris_pyroki.gui import WaistAssistedIKViewer

        ik = WaistAssistedBimanualIK()
        viewer = WaistAssistedIKViewer(
            ik, ik.default_configuration(), port=0, palm_ramp_s=0.50
        )
        try:
            self.assertTrue(viewer.palm_facing.value)
            self.assertEqual(viewer.palm_facing_weight, 1.0)

            viewer.set_palm_facing(False)
            viewer.tick(dt_s=0.25)
            self.assertAlmostEqual(viewer.palm_facing_weight, 0.5)

            viewer.tick(dt_s=0.25)
            self.assertAlmostEqual(viewer.palm_facing_weight, 0.0)

            viewer.set_palm_facing(True)
            viewer.tick(dt_s=0.50)
            self.assertAlmostEqual(viewer.palm_facing_weight, 1.0)
            self.assertIn("palm weight=1.000", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_waist_assisted_viewer_does_not_hard_block_fixed_waist_bounds(self) -> None:
        from igris_pyroki import Pose, WaistAssistedBimanualIK
        from igris_pyroki.gui import WaistAssistedIKViewer

        ik = WaistAssistedBimanualIK()
        viewer = WaistAssistedIKViewer(ik, ik.default_configuration(), port=0)
        try:
            viewer.left.position = np.asarray(viewer.left.position) + [0.0, -0.35, 0.0]
            workspace = ik.workspace.check(
                Pose(viewer.left.position, viewer.left.wxyz),
                Pose(viewer.right.position, viewer.right.wxyz),
            )
            result = viewer.solve_once()

            self.assertFalse(workspace.accepted)
            self.assertNotEqual(viewer.status.value, "WORKSPACE_BLOCKED")
            self.assertIn("fixed-waist workspace=advisory", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_waist_assisted_cli_help_is_dds_free(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import waist_assisted_viser; waist_assisted_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--port", completed.stdout)
        self.assertIn("--no-browser", completed.stdout)
        self.assertIn("DDS-free", completed.stdout)
        self.assertNotIn("--domain-id", completed.stdout)
        self.assertNotIn("--enable-lowcmd", completed.stdout)

    def test_viser_object_pose_source_copies_pose_and_increments_sequence(self) -> None:
        from igris_pyroki.gui.object_teleop import ViserObjectPoseSource

        class Marker:
            position = np.asarray([0.3, -0.1, 0.4])
            wxyz = np.asarray([1.0, 0.0, 0.0, 0.0])

        times = iter((12.0, 12.01))
        source = ViserObjectPoseSource(Marker(), clock=lambda: next(times))

        first = source.sample()
        second = source.sample()

        np.testing.assert_allclose(first.marker.position, [0.3, -0.1, 0.4])
        np.testing.assert_allclose(first.marker.wxyz, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual((first.sequence, second.sequence), (1, 2))
        self.assertEqual((first.source_timestamp_s, second.source_timestamp_s), (12.0, 12.01))
        self.assertEqual(first.source, "viser")

    def test_object_teleop_cli_help_is_dds_free(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import object_teleop_viser; object_teleop_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--port", completed.stdout)
        self.assertIn("--no-browser", completed.stdout)
        self.assertIn("--box-dimensions-m", completed.stdout)
        self.assertIn("DDS-free", completed.stdout)
        self.assertNotIn("--domain-id", completed.stdout)
        self.assertNotIn("--enable-lowcmd", completed.stdout)

    def test_object_teleop_cli_rejects_nonpositive_box_dimension(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_pyroki.cli import object_teleop_viser; object_teleop_viser()"
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                "--box-dimensions-m",
                "0.30",
                "0",
                "0.15",
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )

        self.assertEqual(completed.returncode, 2)
        self.assertIn("positive", completed.stderr)

    def test_object_viewer_places_locks_solves_and_retains_blocked_ghost(self) -> None:
        from igris_pyroki.gui.object_teleop import ObjectCentricIKViewer
        from igris_pyroki.object_control import ObjectCentricBimanualIK
        from igris_pyroki.object_pose import ObjectTeleopState, RigidBimanualGrasp
        from igris_pyroki.geometry import Pose
        from igris_pyroki.waist_assist import WaistAssistedBimanualIK

        ik = WaistAssistedBimanualIK()
        q0 = ik.default_configuration()
        grasp = RigidBimanualGrasp(
            Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        )
        controller = ObjectCentricBimanualIK(ik, grasp)
        viewer = ObjectCentricIKViewer(controller, q0, port=0)
        try:
            self.assertIs(controller.grasp.state, ObjectTeleopState.UNLOCKED)
            self.assertEqual(viewer.status.value, "UNLOCKED")
            hands = ik.forward(q0)
            np.testing.assert_allclose(
                viewer.object_pose.position,
                0.5 * (hands.left.position + hands.right.position),
            )
            self.assertEqual(viewer.box_dimensions_m, (0.30, 0.20, 0.15))

            record = viewer.capture_grasp_lock()
            self.assertEqual(viewer.status.value, "LOCKED")
            self.assertEqual(viewer.session.value, str(record.session_id))
            self.assertTrue(viewer.left_grasp_frame.visible)
            self.assertTrue(viewer.right_grasp_frame.visible)

            viewer.marker.position = np.asarray(viewer.marker.position) + [
                0.03,
                0.0,
                0.0,
            ]
            accepted = viewer.solve_once()
            self.assertTrue(accepted.success, accepted.reasons)
            accepted_q = viewer.ghost_configuration.q_sdk.copy()

            viewer.marker.position = np.asarray(viewer.marker.position) + [
                1.0,
                0.0,
                0.0,
            ]
            rejected = viewer.solve_once()
            self.assertFalse(rejected.success)
            self.assertEqual(viewer.status.value, "OBJECT_IK_BLOCKED")
            np.testing.assert_array_equal(viewer.ghost_configuration.q_sdk, accepted_q)
            self.assertIn("reasons=OBJECT_IK_BLOCKED", viewer.diagnostics.value)

            viewer.unlock()
            self.assertEqual(viewer.status.value, "UNLOCKED")
            self.assertFalse(viewer.left_grasp_frame.visible)
            self.assertFalse(viewer.right_grasp_frame.visible)
        finally:
            viewer.close()

    def test_live_grasp_viewer_starts_35cm_from_torso_without_dds(self) -> None:
        from igris_pyroki._rigid import compose_pose
        from igris_pyroki.geometry import Pose
        from igris_pyroki.grasp_approach import GraspApproachController
        from igris_pyroki.gui.live_grasp import LiveGraspTeleopViewer
        from igris_pyroki.live_grasp import LiveGraspMode, LiveGraspTeleopSession
        from igris_pyroki.palm_contact import PalmContactConfig, PalmContactModel
        from igris_pyroki.upper_body import UpperBodyIK
        from igris_pyroki.vr_object_fusion import VirtualObjectFusion
        from igris_pyroki.waist_assist import WaistAssistedBimanualIK

        ik = WaistAssistedBimanualIK()
        q0 = ik.default_configuration()
        contact = PalmContactModel(PalmContactConfig.for_box((0.30, 0.20, 0.15)))
        session = LiveGraspTeleopSession(
            ik,
            contact,
            GraspApproachController(contact),
            VirtualObjectFusion(),
        )
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            requested_port = occupied.getsockname()[1]
            viewer = LiveGraspTeleopViewer(session, q0, port=requested_port)
        self.assertNotEqual(viewer.port, requested_port)
        self.assertEqual(viewer.port, viewer.server.get_port())
        self.assertEqual(viewer.url, f"http://localhost:{viewer.port}")
        try:
            torso = UpperBodyIK.forward(ik, q0).torso
            expected_box = compose_pose(
                torso,
                Pose([0.35, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
            )
            np.testing.assert_allclose(
                viewer.measured_object.position, expected_box.position, atol=1e-9
            )
            np.testing.assert_allclose(
                viewer.measured_object.wxyz, expected_box.wxyz, atol=1e-9
            )
            scene_handles = (
                viewer.chest,
                viewer.left_controller,
                viewer.right_controller,
                viewer.marker,
                viewer.box,
                viewer.left_contact_point,
                viewer.right_contact_point,
            )
            self.assertTrue(
                all(handle.name.startswith("/igris/") for handle in scene_handles),
                [handle.name for handle in scene_handles],
            )
            initial = viewer.update_once()
            self.assertIs(initial.mode, LiveGraspMode.HAND_TELEOP)
            self.assertFalse(viewer.grasp_lock_button.disabled)
            self.assertEqual(viewer.control_owner.value, "left+right controllers")
            self.assertEqual(viewer.alignment_status.value, "idle")
            self.assertEqual(viewer.candidate_status.value, "valid")
            self.assertEqual(viewer.hard_reasons.value, "none")
            self.assertTrue(viewer.recover_hand_control_button.disabled)
            self.assertAlmostEqual(viewer.marker.scale, 0.04)
            self.assertFalse(viewer.desired_object_handle.visible)
            self.assertTrue(viewer.left_contact_point.show_axes)
            self.assertTrue(viewer.right_contact_point.show_axes)
            auxiliary_names = (
                "measured_object_frame",
                "desired_object_frame",
                "left_grasp_site",
                "right_grasp_site",
                "left_raw_palm",
                "right_raw_palm",
                "left_assisted_palm",
                "right_assisted_palm",
                "left_solved_palm",
                "right_solved_palm",
                "left_virtual_object",
                "right_virtual_object",
            )
            self.assertEqual(
                [name for name in auxiliary_names if hasattr(viewer, name)],
                [],
            )
            self.assertFalse(hasattr(viewer, "role_origins"))
            self.assertFalse(hasattr(viewer, "show_grasp_guides"))
            self.assertFalse(hasattr(viewer, "grasp_assist_checkbox"))
            contact_palms = session.contact.grasp_palms(viewer.measured_object)
            np.testing.assert_allclose(
                viewer.left_contact_point.position,
                contact_palms.left.position,
            )
            np.testing.assert_allclose(
                viewer.right_contact_point.position,
                contact_palms.right.position,
            )
            viewer.left_controller.position = np.asarray(
                viewer.left_controller.position
            ) + [2.0, 0.0, 0.0]
            blocked = session._reject_alignment_preflight("self_collision")
            viewer._redraw(blocked)
            self.assertFalse(blocked.candidate_valid)
            self.assertFalse(viewer.recover_hand_control_button.disabled)

            recovered = viewer.recover_hand_control()
            self.assertTrue(recovered.candidate_valid)
            self.assertTrue(viewer.recover_hand_control_button.disabled)
            self.assertEqual(viewer.control_owner.value, "left+right controllers")
            recovered_wrists = ik.forward(recovered.configuration)
            np.testing.assert_allclose(
                viewer.left_controller.position,
                recovered_wrists.left.position,
            )
            np.testing.assert_allclose(
                viewer.right_controller.position,
                recovered_wrists.right.position,
            )
            left_before = np.asarray(viewer.left_controller.position).copy()
            right_before = np.asarray(viewer.right_controller.position).copy()
            viewer.update_once()
            np.testing.assert_array_equal(
                viewer.left_controller.position, left_before
            )
            np.testing.assert_array_equal(
                viewer.right_controller.position, right_before
            )
            aligning = viewer.lock()
            self.assertIs(aligning.mode, LiveGraspMode.GRASP_ALIGN)
            self.assertTrue(viewer.place_box_button.disabled)
            self.assertTrue(viewer.place_controllers_button.disabled)
            self.assertFalse(viewer.unlock_button.disabled)
            alignment_started = session._latest_input.vr.source_timestamp_s
            viewer.source.clock = lambda: alignment_started + 0.81
            locked = viewer.update_once()
            self.assertIs(locked.mode, LiveGraspMode.OBJECT_TELEOP)
            self.assertTrue(viewer.desired_object_handle.visible)
            self.assertFalse(viewer.left_controller.visible)
            self.assertFalse(viewer.right_controller.visible)
            self.assertEqual(viewer.control_owner.value, "desired object 6D handle")

            measured_before = viewer.measured_object
            viewer.desired_object_handle.position = np.asarray(
                viewer.desired_object_handle.position
            ) + [0.01, 0.0, 0.0]
            viewer.source.clock = lambda: alignment_started + 0.82
            moved = viewer.update_once()
            self.assertTrue(moved.success, moved.diagnostics.hard_reasons)
            assert moved.desired_object is not None
            np.testing.assert_allclose(
                moved.desired_object.position,
                viewer.desired_object_handle.position,
            )
            np.testing.assert_allclose(
                viewer.measured_object.position,
                measured_before.position,
            )
            np.testing.assert_allclose(
                viewer.box.position,
                moved.desired_object.position,
            )
            moved_contacts = session.contact.grasp_palms(moved.desired_object)
            np.testing.assert_allclose(
                viewer.left_contact_point.position,
                moved_contacts.left.position,
            )
            np.testing.assert_allclose(
                viewer.right_contact_point.position,
                moved_contacts.right.position,
            )
            viewer.unlock()
            self.assertFalse(viewer.desired_object_handle.visible)
            self.assertTrue(viewer.left_controller.visible)
            self.assertTrue(viewer.right_controller.visible)
        finally:
            viewer.close()
        self.assertNotIn("cyclonedds", sys.modules)


if __name__ == "__main__":
    unittest.main()
