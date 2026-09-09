from __future__ import annotations

import os
import socket
import subprocess
import sys
import unittest

import numpy as np

from tests.cuda import CUDA_AVAILABLE


class LiveGraspGuiContractTest(unittest.TestCase):
    def test_gui_module_exposes_the_ported_viewers(self) -> None:
        from igris_ik.gui import (
            LiveGraspTeleopViewer,
            RealPalmAlignmentViewer,
            VRNeutralViewer,
            ViserLiveGraspSource,
        )

        self.assertTrue(callable(LiveGraspTeleopViewer))
        self.assertTrue(callable(RealPalmAlignmentViewer))
        self.assertTrue(callable(VRNeutralViewer))
        self.assertTrue(callable(ViserLiveGraspSource))

    def test_live_grasp_cli_help_is_transport_free(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = "src"
        code = "from igris_ik.cli import live_grasp_viser; live_grasp_viser()"
        completed = subprocess.run(
            [sys.executable, "-c", code, "--help"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for option in ("--port", "--no-browser", "--box-dimensions-m"):
            self.assertIn(option, completed.stdout)
        self.assertNotIn("cyclonedds", completed.stderr)


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class LiveGraspViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik.waist_assist import WaistAssistedBimanualIK

        cls.ik = WaistAssistedBimanualIK()
        cls.q0 = cls.ik.default_configuration()

    def test_live_grasp_viewer_starts_35cm_from_torso_without_dds(self) -> None:
        from igris_ik._rigid import compose_pose
        from igris_ik.assets import load_visual_urdf
        from igris_ik.geometry import Pose
        from igris_ik.grasp_approach import GraspApproachController
        from igris_ik.gui.live_grasp import LiveGraspTeleopViewer
        from igris_ik.live_grasp import LiveGraspMode, LiveGraspTeleopSession
        from igris_ik.palm_contact import (
            PalmContactConfig,
            PalmContactModel,
            rcv_friction_clamp_frames,
        )
        from igris_ik.vr_object_fusion import VirtualObjectFusion

        ik = self.ik
        q0 = self.q0
        # the contact model the CLI ships: generic box palms put the alignment path
        # through a self-collision on this arm
        clamp_frames = rcv_friction_clamp_frames(load_visual_urdf(), q0)
        contact = PalmContactModel(
            PalmContactConfig.for_igris_rcv_box(
                (0.30, 0.20, 0.15), wrist_palms=clamp_frames.poses
            )
        )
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
            torso = ik.forward_upper_body(q0).torso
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
