from __future__ import annotations

import math
import unittest

import numpy as np

import igris_pyroki.palm_contact as palm_contact
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.palm_contact import PalmContactConfig, PalmContactModel


IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])


class PalmContactModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PalmContactConfig.for_box((0.30, 0.20, 0.15))
        self.model = PalmContactModel(self.config)

    def test_wrist_palm_round_trip_is_exact(self) -> None:
        wrists = HandPoses(
            Pose([0.30, 0.24, 0.40], IDENTITY.wxyz),
            Pose([0.30, -0.24, 0.40], IDENTITY.wxyz),
        )

        palms = self.model.palms_from_wrists(wrists)
        returned = self.model.wrists_from_palms(palms)

        np.testing.assert_allclose(returned.left.position, wrists.left.position)
        np.testing.assert_allclose(returned.right.position, wrists.right.position)
        self.assertAlmostEqual(abs(returned.left.wxyz @ wrists.left.wxyz), 1.0)
        self.assertAlmostEqual(abs(returned.right.wxyz @ wrists.right.wxyz), 1.0)

    def test_default_grasp_sites_are_on_lateral_box_faces(self) -> None:
        palms = self.model.grasp_palms(IDENTITY)

        np.testing.assert_allclose(palms.left.position, [0.0, 0.10, 0.0])
        np.testing.assert_allclose(palms.right.position, [0.0, -0.10, 0.0])
        residuals = self.model.residuals(palms, IDENTITY)
        self.assertEqual(residuals.left.position_m, 0.0)
        self.assertEqual(residuals.right.position_m, 0.0)
        self.assertLess(residuals.left.orientation_rad, 1e-12)
        self.assertLess(residuals.right.orientation_rad, 1e-12)

    def test_residual_uses_palm_contact_not_wrist_origin(self) -> None:
        nominal = self.model.grasp_palms(IDENTITY)
        displaced = HandPoses(
            nominal.left.translated([0.012, 0.0, 0.0]),
            nominal.right.translated([0.0, 0.0, -0.008]),
        )

        residuals = self.model.residuals(displaced, IDENTITY)

        self.assertAlmostEqual(residuals.left.position_m, 0.012)
        self.assertAlmostEqual(residuals.right.position_m, 0.008)
        self.assertLess(residuals.max_orientation_rad, math.radians(1e-6))

    def test_default_palm_normals_face_toward_box_center(self) -> None:
        from igris_pyroki.realtime.transforms import rotate_vector

        palms = self.model.grasp_palms(IDENTITY)
        left_normal = rotate_vector(palms.left.wxyz, [1.0, 0.0, 0.0])
        right_normal = rotate_vector(palms.right.wxyz, [1.0, 0.0, 0.0])

        np.testing.assert_allclose(left_normal, [0.0, -1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(right_normal, [0.0, 1.0, 0.0], atol=1e-12)

    def test_pregrasp_palms_retract_away_from_each_contact_face(self) -> None:
        contact = self.model.grasp_palms(IDENTITY)

        pregrasp = self.model.pregrasp_palms(IDENTITY, standoff_m=0.08)

        np.testing.assert_allclose(
            pregrasp.left.position,
            contact.left.position + [0.0, 0.08, 0.0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            pregrasp.right.position,
            contact.right.position + [0.0, -0.08, 0.0],
            atol=1e-12,
        )
        self.assertAlmostEqual(abs(pregrasp.left.wxyz @ contact.left.wxyz), 1.0)
        self.assertAlmostEqual(abs(pregrasp.right.wxyz @ contact.right.wxyz), 1.0)

        with self.assertRaisesRegex(ValueError, "standoff_m"):
            self.model.pregrasp_palms(IDENTITY, standoff_m=-0.01)

    def test_igris_rcv_contacts_keep_fingers_down_while_palms_face_box(self) -> None:
        from igris_pyroki.realtime.transforms import rotate_vector

        model = PalmContactModel(
            PalmContactConfig.for_igris_rcv_box((0.30, 0.20, 0.15))
        )

        palms = model.grasp_palms(IDENTITY)

        np.testing.assert_allclose(
            rotate_vector(palms.left.wxyz, [1.0, 0.0, 0.0]),
            [0.0, -1.0, 0.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            rotate_vector(palms.right.wxyz, [1.0, 0.0, 0.0]),
            [0.0, 1.0, 0.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            rotate_vector(palms.left.wxyz, [0.0, 0.0, 1.0]),
            [0.0, 0.0, -1.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            rotate_vector(palms.right.wxyz, [0.0, 0.0, 1.0]),
            [0.0, 0.0, -1.0],
            atol=1e-6,
        )

    def test_invalid_box_dimensions_are_rejected(self) -> None:
        for dimensions in ((0.3, 0.2), (0.3, 0.0, 0.15), (0.3, math.nan, 0.15)):
            with self.subTest(dimensions=dimensions):
                with self.assertRaises(ValueError):
                    PalmContactConfig.for_box(dimensions)


class RcvFrictionClampFrameTest(unittest.TestCase):
    def setUp(self) -> None:
        self.from_landmarks = getattr(
            palm_contact, "friction_clamp_frame_from_landmarks", None
        )
        self.from_robot = getattr(palm_contact, "rcv_friction_clamp_frames", None)
        self.assertIsNotNone(self.from_landmarks)
        self.assertIsNotNone(self.from_robot)

    def test_landmarks_define_midpoint_finger_axis_and_palm_normal(self) -> None:
        frame = self.from_landmarks(
            palm_mcp=[0.0, 0.0, 0.0],
            nonthumb_dip=[0.0, 0.0, 0.10],
            dip_hinge_axis=[0.0, -1.0, 0.0],
        )

        np.testing.assert_allclose(frame.pose.position, [0.0, 0.0, 0.05])
        np.testing.assert_allclose(frame.finger_axis, [0.0, 0.0, 1.0])
        np.testing.assert_allclose(frame.dip_hinge_axis, [0.0, -1.0, 0.0])
        np.testing.assert_allclose(frame.palm_normal, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(frame.approach_axis, frame.palm_normal)

    def test_zero_hand_joint_frames_use_actual_rcv_link_origins(self) -> None:
        from igris_pyroki.waist_assist import WaistAssistedBimanualIK

        ik = WaistAssistedBimanualIK()
        q = ik.to_pyroki(ik.default_configuration())
        frames = self.from_robot(ik.robot, q)
        fk = np.asarray(ik.robot.forward_kinematics(q))

        for side, frame in (("l", frames.left), ("r", frames.right)):
            root = Pose(
                fk[ik.robot.links.names.index(f"{side}_hand_root"), 4:],
                fk[ik.robot.links.names.index(f"{side}_hand_root"), :4],
            )
            palm = Pose(
                fk[ik.robot.links.names.index(f"{side}_hand_본체1_6"), 4:],
                fk[ik.robot.links.names.index(f"{side}_hand_본체1_6"), :4],
            )
            dip = Pose(
                fk[ik.robot.links.names.index(f"{side}_hand_본체1_4"), 4:],
                fk[ik.robot.links.names.index(f"{side}_hand_본체1_4"), :4],
            )
            from igris_pyroki._rigid import relative_pose

            palm_local = relative_pose(root, palm).position
            dip_local = relative_pose(root, dip).position
            np.testing.assert_allclose(
                frame.pose.position,
                0.5 * (palm_local + dip_local),
                atol=1e-8,
            )
            basis = np.column_stack(
                (
                    frame.palm_normal,
                    -frame.dip_hinge_axis,
                    frame.finger_axis,
                )
            )
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(basis), 1.0, places=8)
            from igris_pyroki._rigid import rotate_vector

            np.testing.assert_allclose(
                rotate_vector(frame.pose.wxyz, [1.0, 0.0, 0.0]),
                frame.palm_normal,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                rotate_vector(frame.pose.wxyz, [0.0, 0.0, 1.0]),
                frame.finger_axis,
                atol=1e-8,
            )

    def test_degenerate_landmarks_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "palm_mcp.*nonthumb_dip"):
            self.from_landmarks(
                palm_mcp=[0.0, 0.0, 0.0],
                nonthumb_dip=[0.0, 0.0, 0.0],
                dip_hinge_axis=[0.0, -1.0, 0.0],
            )

        with self.assertRaisesRegex(ValueError, "dip_hinge_axis"):
            self.from_landmarks(
                palm_mcp=[0.0, 0.0, 0.0],
                nonthumb_dip=[0.0, 0.0, 0.1],
                dip_hinge_axis=[0.0, 0.0, 1.0],
            )


if __name__ == "__main__":
    unittest.main()
