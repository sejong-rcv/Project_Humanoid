from __future__ import annotations

import os
import socket
import subprocess
import sys
import unittest

import numpy as np


class GuiContractTest(unittest.TestCase):
    def test_gui_module_exposes_supported_viewers(self) -> None:
        from igris_pyroki.gui import (
            LiveGraspTeleopViewer,
            RealRobotViewer,
            VRNeutralViewer,
            ViserLiveGraspSource,
        )

        self.assertTrue(callable(LiveGraspTeleopViewer))
        self.assertTrue(callable(RealRobotViewer))
        self.assertTrue(callable(VRNeutralViewer))
        self.assertTrue(callable(ViserLiveGraspSource))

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
            "assert 'igris_pyroki.gui' not in sys.modules; "
            "assert 'viser' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=environment)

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
