from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from igris_pyroki._rigid import compose_pose, relative_pose
from igris_pyroki.geometry import HandPoses, Pose, UpperBodyPoses
from igris_pyroki.grasp_approach import GraspApproachController
from igris_pyroki.live_grasp import LiveGraspInput, LiveGraspMode, LiveGraspTeleopSession
from igris_pyroki.object_pose import ObjectPoseSample
from igris_pyroki.palm_contact import PalmContactConfig, PalmContactModel
from igris_pyroki.vr_object_fusion import VirtualObjectFusion, VrControllerSample
from igris_pyroki.waist_assist import WaistAssistedBimanualIK


IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
LIVE_GRASP_PROFILES = (
    ((0.03, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((-0.03, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.03, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, -0.03, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.03), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, -0.01), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.03, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-0.03, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.15, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, -0.15, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.15)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, -0.15)),
)


def axis_angle_pose(translation, rotation_vector) -> Pose:
    vector = np.asarray(rotation_vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        quaternion = np.asarray([1.0, 0.0, 0.0, 0.0])
    else:
        quaternion = np.asarray(
            [math.cos(angle / 2.0), *(math.sin(angle / 2.0) * vector / angle)]
        )
    return Pose(translation, quaternion)


def make_real_ready_session(ik: WaistAssistedBimanualIK | None = None):
    ik = ik or WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    ik.reset(q0)
    wrists = ik.forward(q0)
    world_object = Pose(
        0.5 * (wrists.left.position + wrists.right.position),
        [1.0, 0.0, 0.0, 0.0],
    )
    base = PalmContactConfig.for_box((0.30, 0.20, 0.15))
    nominal = PalmContactModel(base).grasp_palms(world_object)
    contact = PalmContactModel(
        PalmContactConfig(
            wrist_palms=HandPoses(
                relative_pose(wrists.left, nominal.left),
                relative_pose(wrists.right, nominal.right),
            ),
            object_grasp_sites=base.object_grasp_sites,
        )
    )
    session = LiveGraspTeleopSession(
        ik,
        contact,
        GraspApproachController(contact),
        VirtualObjectFusion(),
    )
    vr = VrControllerSample(
        UpperBodyPoses(IDENTITY, wrists.left, wrists.right),
        source_timestamp_s=1.0,
        received_at_s=1.001,
        sequence=1,
        valid=True,
        session_id="profile-vr",
    )
    measured = ObjectPoseSample(
        marker=world_object,
        source_timestamp_s=1.0,
        received_at_s=1.001,
        sequence=1,
        valid=True,
        source="profile-object",
    )
    session.initialize(LiveGraspInput(vr, measured), q0)
    ready_input = LiveGraspInput(
        replace(vr, source_timestamp_s=1.01, received_at_s=1.011, sequence=2),
        replace(measured, source_timestamp_s=1.01, received_at_s=1.011, sequence=2),
    )
    return session, ready_input, q0


def next_input(
    previous: LiveGraspInput,
    *,
    left: Pose | None = None,
    right: Pose | None = None,
    sequence: int | None = None,
    session_id: str | None = None,
) -> LiveGraspInput:
    resolved_sequence = previous.vr.sequence + 1 if sequence is None else sequence
    timestamp = 1.0 + resolved_sequence * 0.01
    return LiveGraspInput(
        replace(
            previous.vr,
            poses=UpperBodyPoses(
                previous.vr.poses.torso,
                left or previous.vr.poses.left,
                right or previous.vr.poses.right,
            ),
            source_timestamp_s=timestamp,
            received_at_s=timestamp + 0.001,
            sequence=resolved_sequence,
            session_id=session_id or previous.vr.session_id,
        ),
        replace(
            previous.measured_object,
            source_timestamp_s=timestamp,
            received_at_s=timestamp + 0.001,
            sequence=resolved_sequence,
        ),
    )


def rigid_controller_motion(
    session: LiveGraspTeleopSession,
    locked_input: LiveGraspInput,
    translation,
    rotation_vector,
) -> LiveGraspInput:
    record = session.virtual_object.record
    assert record is not None
    pair = record.chest_virtual_object
    delta = axis_angle_pose(translation, rotation_vector)

    def move(controller: Pose) -> Pose:
        return compose_pose(pair, compose_pose(delta, relative_pose(pair, controller)))

    return next_input(
        locked_input,
        left=move(locked_input.vr.poses.left),
        right=move(locked_input.vr.poses.right),
    )


class LiveGraspRealSolverProfilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = WaistAssistedBimanualIK()
        q0 = cls.ik.default_configuration()
        cls.ik.warmup(q0)

    def test_real_solver_lock_and_unlock_are_continuous(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        ready = session.update(ready_input)
        self.assertIs(ready.mode, LiveGraspMode.GRASP_READY)
        locked = session.lock()
        np.testing.assert_array_equal(locked.q_sdk, ready.q_sdk)
        unlocked = session.unlock()
        np.testing.assert_array_equal(unlocked.q_sdk, locked.q_sdk)

    def test_rigid_controller_profiles_preserve_object_grasp(self) -> None:
        for translation, rotation_vector in LIVE_GRASP_PROFILES:
            with self.subTest(translation=translation, rotation=rotation_vector):
                session, ready_input, _ = make_real_ready_session(self.ik)
                ready = session.update(ready_input)
                self.assertIs(ready.mode, LiveGraspMode.GRASP_READY)
                session.lock()
                result = session.update(
                    rigid_controller_motion(
                        session, ready_input, translation, rotation_vector
                    )
                )
                self.assertTrue(result.success, result.diagnostics.command_reasons)
                diagnostics = result.diagnostics.object_diagnostics
                self.assertIsNotNone(diagnostics)
                assert diagnostics is not None
                self.assertLessEqual(
                    diagnostics.closure_error.position_m,
                    session.ik.config.max_hand_position_error_m,
                )

    def test_operator_position_disagreement_retains_complete_command(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        locked = session.lock()
        rejected = session.update(
            next_input(
                ready_input,
                left=ready_input.vr.poses.left.translated([0.04, 0.0, 0.0]),
                right=ready_input.vr.poses.right.translated([-0.04, 0.0, 0.0]),
            )
        )
        self.assertFalse(rejected.success)
        self.assertIs(rejected.mode, LiveGraspMode.OBJECT_TELEOP)
        self.assertEqual(
            rejected.diagnostics.command_reasons, ("operator_closure_position",)
        )
        np.testing.assert_array_equal(rejected.q_sdk, locked.q_sdk)
        np.testing.assert_array_equal(
            rejected.desired_object.position, locked.desired_object.position
        )

    def test_operator_orientation_disagreement_retains_complete_command(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        locked = session.lock()
        left = compose_pose(
            ready_input.vr.poses.left,
            axis_angle_pose((0.0, 0.0, 0.0), (math.radians(20.0), 0.0, 0.0)),
        )
        rejected = session.update(next_input(ready_input, left=left))
        self.assertFalse(rejected.success)
        self.assertEqual(
            rejected.diagnostics.command_reasons,
            ("operator_closure_orientation",),
        )
        np.testing.assert_array_equal(rejected.q_sdk, locked.q_sdk)

    def test_unreachable_rigid_object_motion_is_atomic(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        locked = session.lock()
        rejected = session.update(
            rigid_controller_motion(session, ready_input, (1.0, 0.0, 0.0), (0, 0, 0))
        )
        self.assertFalse(rejected.success)
        self.assertEqual(
            rejected.diagnostics.command_reasons,
            (
                "OBJECT_IK_BLOCKED",
                "hand_position_residual",
                "hand_orientation_residual",
                "object_tracking_residual",
                "bimanual_closure_residual",
            ),
        )
        np.testing.assert_array_equal(rejected.q_sdk, locked.q_sdk)
        np.testing.assert_array_equal(
            rejected.desired_object.position, locked.desired_object.position
        )

    def test_out_of_order_and_changed_session_fault_lock_atomically(self) -> None:
        for case in ("order", "session"):
            with self.subTest(case=case):
                session, ready_input, _ = make_real_ready_session(self.ik)
                session.update(ready_input)
                locked = session.lock()
                if case == "order":
                    bad = next_input(ready_input, sequence=2)
                    expected = "vr_sequence_not_progressing"
                else:
                    bad = next_input(ready_input, session_id="profile-vr-new")
                    expected = "vr_session_changed"
                rejected = session.update(bad)
                self.assertFalse(rejected.success)
                self.assertIs(rejected.mode, LiveGraspMode.FAULT_LOCKED)
                self.assertEqual(rejected.diagnostics.command_reasons, (expected,))
                np.testing.assert_array_equal(rejected.q_sdk, locked.q_sdk)

    def test_unlock_then_relock_uses_new_session_identity_without_jump(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        first_lock = session.lock()
        first_identity = session.virtual_object.record.session_id
        unlocked = session.unlock()
        np.testing.assert_array_equal(unlocked.q_sdk, first_lock.q_sdk)
        ready_again = session.update(next_input(ready_input))
        self.assertIs(ready_again.mode, LiveGraspMode.GRASP_READY)
        second_lock = session.lock()
        self.assertGreater(session.virtual_object.record.session_id, first_identity)
        np.testing.assert_array_equal(second_lock.q_sdk, ready_again.q_sdk)


if __name__ == "__main__":
    unittest.main()
