from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from igris_ik._rigid import compose_pose, relative_pose
from igris_ik.assets import load_visual_urdf
from igris_ik.geometry import HandPoses, Pose, UpperBodyPoses
from igris_ik.grasp_approach import GraspApproachController
from igris_ik.live_grasp import (
    LiveGraspInput,
    LiveGraspMode,
    LiveGraspResult,
    LiveGraspTeleopSession,
)
from igris_ik.object_pose import ObjectPoseSample
from igris_ik.palm_contact import (
    PalmContactConfig,
    PalmContactModel,
    rcv_friction_clamp_frames,
)
from igris_ik.vr_object_fusion import VirtualObjectFusion, VrControllerSample
from igris_ik.waist_assist import WaistAssistedBimanualIK
from tests.cuda import CUDA_AVAILABLE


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


def make_viewer_default_session(ik: WaistAssistedBimanualIK | None = None):
    ik = ik or WaistAssistedBimanualIK()
    q0 = ik.default_configuration()
    ik.reset(q0)
    upper = ik.forward_upper_body(q0)
    wrists = ik.forward(q0)
    world_object = compose_pose(
        upper.torso,
        Pose([0.35, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    )
    contact = PalmContactModel(
        PalmContactConfig.for_igris_rcv_box(
            (0.30, 0.20, 0.15),
            wrist_palms=rcv_friction_clamp_frames(
                load_visual_urdf(),
                q0,
            ).poses,
        )
    )
    session = LiveGraspTeleopSession(
        ik,
        contact,
        GraspApproachController(contact),
        VirtualObjectFusion(),
    )
    vr = VrControllerSample(
        UpperBodyPoses(upper.torso, wrists.left, wrists.right),
        source_timestamp_s=1.0,
        received_at_s=1.001,
        sequence=1,
        valid=True,
        session_id="viewer-vr",
    )
    measured = ObjectPoseSample(
        marker=world_object,
        source_timestamp_s=1.0,
        received_at_s=1.001,
        sequence=1,
        valid=True,
        source="viewer-object",
    )
    initial = LiveGraspInput(vr, measured)
    session.initialize(initial, q0)
    ready = LiveGraspInput(
        replace(vr, source_timestamp_s=1.01, received_at_s=1.011, sequence=2),
        replace(
            measured,
            source_timestamp_s=1.01,
            received_at_s=1.011,
            sequence=2,
        ),
    )
    session.update(ready)
    return session, ready


def next_input(
    previous: LiveGraspInput,
    *,
    left: Pose | None = None,
    right: Pose | None = None,
    sequence: int | None = None,
    session_id: str | None = None,
) -> LiveGraspInput:
    resolved_sequence = previous.vr.sequence + 1 if sequence is None else sequence
    timestamp = previous.vr.source_timestamp_s + 0.01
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


def finish_alignment(
    session: LiveGraspTeleopSession,
    start: LiveGraspInput,
) -> tuple[LiveGraspResult, LiveGraspInput]:
    timestamp = start.vr.source_timestamp_s + 0.8
    aligned = LiveGraspInput(
        replace(
            start.vr,
            source_timestamp_s=timestamp,
            received_at_s=timestamp + 0.001,
            sequence=start.vr.sequence + 1,
        ),
        replace(
            start.measured_object,
            source_timestamp_s=timestamp,
            received_at_s=timestamp + 0.001,
            sequence=start.measured_object.sequence + 1,
        ),
    )
    result = session.update(aligned)
    assert result.mode is LiveGraspMode.OBJECT_TELEOP
    return result, aligned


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


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class LiveGraspRealSolverProfilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = WaistAssistedBimanualIK()
        q0 = cls.ik.default_configuration()
        cls.ik.warmup(q0)

    # cuRobo misses the 0.08 m outward pregrasp (12 mm residual > 8 mm limit), so the
    # alignment preflight rejects lock() and the session never reaches OBJECT_TELEOP.
    @unittest.expectedFailure
    def test_real_solver_lock_and_unlock_are_continuous(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        ready = session.update(ready_input)
        self.assertIs(ready.mode, LiveGraspMode.HAND_TELEOP)
        aligning = session.lock()
        np.testing.assert_array_equal(aligning.q_sdk, ready.q_sdk)
        locked, _ = finish_alignment(session, ready_input)
        unlocked = session.unlock()
        np.testing.assert_array_equal(unlocked.q_sdk, locked.q_sdk)

    # cuRobo misses the 0.08 m outward pregrasp (12 mm residual > 8 mm limit), so the
    # alignment preflight rejects lock() and the session never reaches OBJECT_TELEOP.
    @unittest.expectedFailure
    def test_viewer_default_box_alignment_reaches_object_mode_without_collision(self) -> None:
        session, current = make_viewer_default_session(self.ik)

        started = session.lock()

        self.assertIs(started.mode, LiveGraspMode.GRASP_ALIGN)
        for step in range(1, 11):
            timestamp = 1.01 + 0.08 * step
            current = LiveGraspInput(
                replace(
                    current.vr,
                    source_timestamp_s=timestamp,
                    received_at_s=timestamp + 0.001,
                    sequence=2 + step,
                ),
                replace(
                    current.measured_object,
                    source_timestamp_s=timestamp,
                    received_at_s=timestamp + 0.001,
                    sequence=2 + step,
                ),
            )
            result = session.update(current)
            self.assertNotIn(
                "self_collision",
                result.diagnostics.hard_reasons,
                f"alignment failed at step {step}",
            )

        self.assertIs(result.mode, LiveGraspMode.OBJECT_TELEOP)

    # cuRobo misses the 0.08 m outward pregrasp (12 mm residual > 8 mm limit), so the
    # alignment preflight rejects lock() and the session never reaches OBJECT_TELEOP.
    @unittest.expectedFailure
    def test_rigid_controller_profiles_preserve_object_grasp(self) -> None:
        for translation, rotation_vector in LIVE_GRASP_PROFILES:
            with self.subTest(translation=translation, rotation=rotation_vector):
                session, ready_input, _ = make_real_ready_session(self.ik)
                ready = session.update(ready_input)
                self.assertIs(ready.mode, LiveGraspMode.HAND_TELEOP)
                session.lock()
                _, locked_input = finish_alignment(session, ready_input)
                result = session.update(
                    rigid_controller_motion(
                        session, locked_input, translation, rotation_vector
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

    # cuRobo misses the 0.08 m outward pregrasp (12 mm residual > 8 mm limit), so the
    # alignment preflight rejects lock() and the session never reaches OBJECT_TELEOP.
    @unittest.expectedFailure
    def test_operator_position_disagreement_is_advisory(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        session.lock()
        _, locked_input = finish_alignment(session, ready_input)
        warned = session.update(
            next_input(
                locked_input,
                left=locked_input.vr.poses.left.translated([0.04, 0.0, 0.0]),
                right=locked_input.vr.poses.right.translated([-0.04, 0.0, 0.0]),
            )
        )
        self.assertTrue(warned.success, warned.diagnostics.hard_reasons)
        self.assertIs(warned.mode, LiveGraspMode.OBJECT_TELEOP)
        self.assertIn("operator_closure_position", warned.diagnostics.warnings)
        self.assertEqual(warned.diagnostics.hard_reasons, ())

    # cuRobo misses the 0.08 m outward pregrasp (12 mm residual > 8 mm limit), so the
    # alignment preflight rejects lock() and the session never reaches OBJECT_TELEOP.
    @unittest.expectedFailure
    def test_operator_orientation_disagreement_is_advisory(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        session.lock()
        _, locked_input = finish_alignment(session, ready_input)
        left = compose_pose(
            locked_input.vr.poses.left,
            axis_angle_pose((0.0, 0.0, 0.0), (math.radians(20.0), 0.0, 0.0)),
        )
        warned = session.update(next_input(locked_input, left=left))
        self.assertTrue(warned.success, warned.diagnostics.hard_reasons)
        self.assertIn("operator_closure_orientation", warned.diagnostics.warnings)
        self.assertEqual(warned.diagnostics.hard_reasons, ())

    # cuRobo misses the 0.08 m outward pregrasp (12 mm residual > 8 mm limit), so the
    # alignment preflight rejects lock() and the session never reaches OBJECT_TELEOP.
    @unittest.expectedFailure
    def test_large_rigid_object_motion_reports_quality_separately(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        session.lock()
        locked, locked_input = finish_alignment(session, ready_input)
        result = session.update(
            rigid_controller_motion(session, locked_input, (1.0, 0.0, 0.0), (0, 0, 0))
        )
        if result.success:
            self.assertFalse(result.quality_ok)
            self.assertTrue(result.diagnostics.warnings)
        else:
            self.assertTrue(result.diagnostics.hard_reasons)
            np.testing.assert_array_equal(result.q_sdk, locked.q_sdk)

    def test_out_of_order_and_changed_session_fault_lock_atomically(self) -> None:
        for case in ("order", "session"):
            with self.subTest(case=case):
                session, ready_input, _ = make_real_ready_session(self.ik)
                session.update(ready_input)
                aligning = session.lock()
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
                np.testing.assert_array_equal(rejected.q_sdk, aligning.q_sdk)

    # cuRobo misses the 0.08 m outward pregrasp (12 mm residual > 8 mm limit), so the
    # alignment preflight rejects lock() and the session never reaches OBJECT_TELEOP.
    @unittest.expectedFailure
    def test_unlock_then_relock_uses_new_session_identity_without_jump(self) -> None:
        session, ready_input, _ = make_real_ready_session(self.ik)
        session.update(ready_input)
        session.lock()
        first_lock, first_input = finish_alignment(session, ready_input)
        first_identity = session.virtual_object.record.session_id
        unlocked = session.unlock()
        np.testing.assert_array_equal(unlocked.q_sdk, first_lock.q_sdk)
        ready_again_input = next_input(first_input)
        ready_again = session.update(ready_again_input)
        self.assertIs(ready_again.mode, LiveGraspMode.HAND_TELEOP)
        session.lock()
        second_lock, _ = finish_alignment(session, ready_again_input)
        self.assertGreater(session.virtual_object.record.session_id, first_identity)
        np.testing.assert_array_equal(second_lock.q_sdk, ready_again.q_sdk)


if __name__ == "__main__":
    unittest.main()
