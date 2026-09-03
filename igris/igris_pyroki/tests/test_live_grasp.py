from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose, UpperBodyPoses
from igris_pyroki.grasp_approach import GraspApproachController
from igris_pyroki.live_grasp import (
    LiveGraspFault,
    LiveGraspInput,
    LiveGraspMode,
    LiveGraspTeleopSession,
)
from igris_pyroki.object_pose import ObjectPoseSample
from igris_pyroki.palm_contact import PalmContactConfig, PalmContactModel
from igris_pyroki.result import WaistAssistDiagnostics, WaistAssistIKResult
from igris_pyroki.vr_object_fusion import VirtualObjectFusion, VrControllerSample


IDENTITY = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])


class DeterministicWaistIK:
    """Exact in-memory kinematics used to isolate ownership semantics."""

    def __init__(self, initial_hands: HandPoses) -> None:
        self.config = SimpleNamespace(
            max_hand_position_error_m=0.01,
            max_hand_orientation_error_rad=0.2,
        )
        self._default = RobotConfiguration.from_sdk(np.zeros(31))
        self._hands = {self._key(self._default): initial_hands}
        self.solve_calls = 0
        self.last_palm_facing_weight: float | None = None
        self.last_targets: HandPoses | None = None
        self.last_candidate: RobotConfiguration | None = None
        self.seeds: list[RobotConfiguration] = []
        self.next_reasons: tuple[str, ...] = ()
        self.next_collision_free = True
        self.fail_on_solve_call: int | None = None

    @staticmethod
    def _key(configuration: RobotConfiguration) -> bytes:
        return configuration.q_sdk.tobytes()

    def default_configuration(self) -> RobotConfiguration:
        return self._default

    def reset(self, configuration: RobotConfiguration) -> None:
        self.forward(configuration)

    def forward(self, configuration: RobotConfiguration) -> HandPoses:
        return self._hands[self._key(configuration)]

    def solve(
        self,
        configuration: RobotConfiguration,
        targets: HandPoses,
        *,
        palm_facing_weight: float = 0.0,
    ) -> WaistAssistIKResult:
        self.solve_calls += 1
        self.last_palm_facing_weight = palm_facing_weight
        self.last_targets = targets
        self.seeds.append(configuration)
        current = self.forward(configuration)
        unchanged = all(
            np.allclose(actual.position, target.position)
            and abs(float(actual.wxyz @ target.wxyz)) > 1.0 - 1e-12
            for actual, target in (
                (current.left, targets.left),
                (current.right, targets.right),
            )
        )
        if unchanged:
            candidate = configuration
        else:
            raw = configuration.q_sdk.copy()
            raw[3] += 0.001
            candidate = RobotConfiguration.from_sdk(raw)
            self._hands[self._key(candidate)] = targets
        self.last_candidate = candidate
        diagnostics = WaistAssistDiagnostics(
            solve_time_s=0.001,
            left_position_error_m=0.0,
            right_position_error_m=0.0,
            left_orientation_error_rad=0.0,
            right_orientation_error_rad=0.0,
            min_collision_distance_m=0.1,
            hand_separation_m=float(
                np.linalg.norm(targets.left.position - targets.right.position)
            ),
        )
        injected_collision = self.solve_calls == self.fail_on_solve_call
        reasons = ("self_collision",) if injected_collision else self.next_reasons
        collision_free = False if injected_collision else self.next_collision_free
        return WaistAssistIKResult(
            configuration=candidate,
            success=not reasons,
            collision_free=collision_free,
            reasons=reasons,
            diagnostics=diagnostics,
        )


def make_input(
    nominal: HandPoses,
    sequence: int,
    *,
    left_delta=(0.0, 0.0, 0.0),
    right_delta=(0.0, 0.0, 0.0),
    object_delta=(0.0, 0.0, 0.0),
    vr_session="viser-vr-1",
    timestamp: float | None = None,
) -> LiveGraspInput:
    timestamp = 1.0 + sequence * 0.01 if timestamp is None else float(timestamp)
    vr = VrControllerSample(
        poses=UpperBodyPoses(
            IDENTITY,
            nominal.left.translated(left_delta),
            nominal.right.translated(right_delta),
        ),
        source_timestamp_s=timestamp,
        received_at_s=timestamp + 0.001,
        sequence=sequence,
        valid=True,
        session_id=vr_session,
    )
    measured = ObjectPoseSample(
        marker=IDENTITY.translated(object_delta),
        source_timestamp_s=timestamp,
        received_at_s=timestamp + 0.001,
        sequence=sequence,
        valid=True,
        source="viser-object-1",
    )
    return LiveGraspInput(vr, measured)


class LiveGraspSessionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.contact = PalmContactModel(
            PalmContactConfig.for_box((0.30, 0.20, 0.15))
        )
        self.nominal = self.contact.grasp_palms(IDENTITY)
        self.ik = DeterministicWaistIK(
            self.contact.wrists_from_palms(self.nominal)
        )
        self.session = LiveGraspTeleopSession(
            self.ik,
            self.contact,
            GraspApproachController(self.contact),
            VirtualObjectFusion(),
        )
        self.q0 = self.ik.default_configuration()
        self.session.initialize(make_input(self.nominal, 1), self.q0)

    def _finish_alignment(
        self,
        *,
        sequence: int = 3,
        timestamp: float = 1.82,
    ):
        result = self.session.update(
            make_input(self.nominal, sequence, timestamp=timestamp)
        )
        self.assertIs(result.mode, LiveGraspMode.OBJECT_TELEOP)
        return result

    def test_hand_mode_uses_unmodified_controller_targets(self) -> None:
        moved = make_input(
            self.nominal,
            2,
            left_delta=(0.025, 0.010, 0.0),
            right_delta=(-0.015, 0.0, 0.020),
        )

        result = self.session.update(moved)

        self.assertIs(result.mode, LiveGraspMode.HAND_TELEOP)
        assert self.ik.last_targets is not None
        assert result.raw_wrist_targets is not None
        assert result.assisted_wrist_targets is not None
        np.testing.assert_allclose(
            self.ik.last_targets.left.position,
            result.raw_wrist_targets.left.position,
        )
        np.testing.assert_allclose(
            self.ik.last_targets.right.position,
            result.raw_wrist_targets.right.position,
        )
        np.testing.assert_array_equal(
            result.assisted_wrist_targets.left.position,
            result.raw_wrist_targets.left.position,
        )

    def test_residual_only_candidate_advances_and_becomes_next_seed(self) -> None:
        self.ik.next_reasons = (
            "hand_position_residual",
            "hand_orientation_residual",
        )
        result = self.session.update(
            make_input(
                self.nominal,
                2,
                left_delta=(0.20, 0.0, 0.0),
            )
        )

        self.assertTrue(result.candidate_valid)
        self.assertFalse(result.quality_ok)
        self.assertEqual(result.diagnostics.hard_reasons, ())
        self.assertEqual(result.diagnostics.warnings, self.ik.next_reasons)
        assert self.ik.last_candidate is not None
        np.testing.assert_array_equal(result.q_sdk, self.ik.last_candidate.q_sdk)

        self.session.update(
            make_input(self.nominal, 3, left_delta=(0.21, 0.0, 0.0))
        )
        np.testing.assert_array_equal(self.ik.seeds[-1].q_sdk, result.q_sdk)

    def test_self_collision_retains_last_complete_hand_configuration(self) -> None:
        accepted = self.session.update(make_input(self.nominal, 2))
        self.ik.next_reasons = ("self_collision",)
        self.ik.next_collision_free = False

        rejected = self.session.update(
            make_input(self.nominal, 3, left_delta=(0.05, 0.0, 0.0))
        )

        self.assertFalse(rejected.candidate_valid)
        self.assertEqual(rejected.diagnostics.hard_reasons, ("self_collision",))
        np.testing.assert_array_equal(rejected.q_sdk, accepted.q_sdk)

    def test_lock_aligns_for_eight_tenths_before_capturing(self) -> None:
        ready_input = make_input(self.nominal, 2)
        ready = self.session.update(ready_input)

        started = self.session.lock()
        self.assertIs(started.mode, LiveGraspMode.GRASP_ALIGN)
        self.assertIsNone(self.session.virtual_object.record)
        self.assertIsNone(self.session.object_controller.grasp.record)

        midpoint = self.session.update(
            make_input(
                self.nominal,
                3,
                left_delta=(0.30, 0.0, 0.0),
                right_delta=(-0.30, 0.0, 0.0),
                timestamp=1.42,
            )
        )
        self.assertIs(midpoint.mode, LiveGraspMode.GRASP_ALIGN)
        self.assertAlmostEqual(midpoint.alignment_progress, 0.5)
        pregrasp_wrists = self.contact.wrists_from_palms(
            self.contact.pregrasp_palms(
                IDENTITY,
                standoff_m=self.session.alignment.config.pregrasp_standoff_m,
            )
        )
        assert self.ik.last_targets is not None
        np.testing.assert_allclose(
            self.ik.last_targets.left.position, pregrasp_wrists.left.position
        )

        finished = self._finish_alignment(sequence=4, timestamp=1.82)
        self.assertEqual(finished.alignment_progress, 1.0)
        self.assertIsNotNone(self.session.virtual_object.record)
        self.assertIsNotNone(self.session.object_controller.grasp.record)

    def test_alignment_collision_cancels_without_capturing(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        self.ik.next_reasons = ("self_collision",)
        self.ik.next_collision_free = False

        cancelled = self.session.update(
            make_input(self.nominal, 3, timestamp=1.42)
        )

        self.assertIs(cancelled.mode, LiveGraspMode.HAND_TELEOP)
        self.assertFalse(cancelled.candidate_valid)
        self.assertIn("grasp_alignment_failed:self_collision", cancelled.diagnostics.hard_reasons)
        self.assertIsNone(self.session.virtual_object.record)
        self.assertIsNone(self.session.object_controller.grasp.record)

    def test_lock_preflight_rejects_collision_before_alignment_and_latches_reason(self) -> None:
        ready_input = make_input(self.nominal, 2)
        ready = self.session.update(ready_input)
        self.ik.fail_on_solve_call = self.ik.solve_calls + 4

        rejected = self.session.lock()

        self.assertIs(rejected.mode, LiveGraspMode.HAND_TELEOP)
        self.assertFalse(rejected.success)
        self.assertEqual(
            rejected.diagnostics.hard_reasons,
            ("grasp_alignment_preflight_failed:self_collision",),
        )
        np.testing.assert_array_equal(rejected.q_sdk, ready.q_sdk)
        self.assertFalse(self.session.alignment.active)

        retained = self.session.update(make_input(self.nominal, 3))
        self.assertTrue(retained.candidate_valid)
        self.assertIn(
            "grasp_alignment_preflight_failed:self_collision",
            retained.diagnostics.warnings,
        )

    def test_recover_hand_control_recenters_after_rejected_candidate(self) -> None:
        ready_input = make_input(self.nominal, 2)
        ready = self.session.update(ready_input)
        self.ik.fail_on_solve_call = self.ik.solve_calls + 4
        rejected = self.session.lock()
        self.assertFalse(rejected.candidate_valid)

        recovered = self.session.recover_hand_control(
            make_input(self.nominal, 3)
        )

        self.assertIs(recovered.mode, LiveGraspMode.HAND_TELEOP)
        self.assertTrue(recovered.success)
        self.assertTrue(recovered.candidate_valid)
        self.assertEqual(recovered.diagnostics.hard_reasons, ())
        self.assertNotIn(
            "grasp_alignment_preflight_failed:self_collision",
            recovered.diagnostics.warnings,
        )
        np.testing.assert_array_equal(recovered.q_sdk, ready.q_sdk)
        self.assertTrue(self.session.can_lock)

    def test_recover_hand_control_requires_a_blocked_hand_candidate(self) -> None:
        self.session.update(make_input(self.nominal, 2))

        with self.assertRaisesRegex(LiveGraspFault, "hand_control_not_blocked"):
            self.session.recover_hand_control(make_input(self.nominal, 3))

    def test_operator_disagreement_is_advisory_in_object_mode(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        self._finish_alignment()
        accepted = self.session.update(
            make_input(
                self.nominal,
                4,
                left_delta=(0.01, 0.0, 0.0),
                right_delta=(0.01, 0.0, 0.0),
                object_delta=(0.01, 0.0, 0.0),
                timestamp=1.83,
            )
        )
        warned = self.session.update(
            make_input(
                self.nominal,
                5,
                left_delta=(0.08, 0.0, 0.0),
                right_delta=(-0.08, 0.0, 0.0),
                timestamp=1.84,
            )
        )

        self.assertTrue(accepted.success)
        self.assertTrue(warned.success)
        self.assertIs(warned.mode, LiveGraspMode.OBJECT_TELEOP)
        self.assertIn(
            "operator_closure_position", warned.diagnostics.warnings
        )
        self.assertEqual(warned.diagnostics.hard_reasons, ())
        self.assertFalse(warned.quality_ok)

    def test_direct_object_target_owns_both_hands_after_lock(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        locked = self._finish_alignment()
        desired = IDENTITY.translated([0.04, -0.02, 0.03])

        result = self.session.update_object_target(
            make_input(self.nominal, 4, timestamp=1.83),
            desired,
        )

        self.assertTrue(result.success, result.diagnostics.hard_reasons)
        self.assertIs(result.mode, LiveGraspMode.OBJECT_TELEOP)
        assert result.desired_object is not None
        np.testing.assert_allclose(result.desired_object.position, desired.position)
        self.assertGreater(
            np.linalg.norm(result.q_sdk - locked.q_sdk),
            0.0,
        )

    def test_direct_object_target_requires_object_ownership(self) -> None:
        self.session.update(make_input(self.nominal, 2))

        with self.assertRaisesRegex(LiveGraspFault, "object_not_locked"):
            self.session.update_object_target(
                make_input(self.nominal, 3),
                IDENTITY,
            )

    def test_unlock_recenters_independent_hands_without_jump(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        locked = self._finish_alignment()
        unlocked = self.session.unlock()
        np.testing.assert_array_equal(unlocked.configuration.q_sdk, locked.q_sdk)

        first = self.session.update(make_input(self.nominal, 4, timestamp=1.83))
        np.testing.assert_array_equal(first.configuration.q_sdk, locked.q_sdk)
        self.assertIs(first.mode, LiveGraspMode.HAND_TELEOP)

    def test_unlock_recenters_on_explicit_current_controller_poses(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        self._finish_alignment()
        moved = self.session.update_object_target(
            make_input(self.nominal, 4, timestamp=1.83),
            IDENTITY.translated([0.03, 0.0, 0.0]),
        )
        current_wrists = self.ik.forward(moved.configuration)
        release_input = make_input(current_wrists, 5, timestamp=1.84)

        unlocked = self.session.unlock(release_input)
        first = self.session.update(
            make_input(current_wrists, 6, timestamp=1.85)
        )

        np.testing.assert_array_equal(unlocked.q_sdk, moved.q_sdk)
        np.testing.assert_array_equal(first.q_sdk, moved.q_sdk)

    def test_unlock_during_alignment_cancels_pending_lock(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()

        cancelled = self.session.unlock()

        self.assertIs(cancelled.mode, LiveGraspMode.HAND_TELEOP)
        self.assertIsNone(self.session.virtual_object.record)
        self.assertIsNone(self.session.object_controller.grasp.record)

    def test_changed_vr_session_fault_locks_without_auto_unlock(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        moved_input = make_input(
            self.nominal,
            3,
            vr_session="viser-vr-2",
            timestamp=1.42,
        )
        faulted = self.session.update(moved_input)

        self.assertFalse(faulted.success)
        self.assertIs(faulted.mode, LiveGraspMode.FAULT_LOCKED)
        self.assertIn("vr_session_changed", faulted.diagnostics.command_reasons)
        with self.assertRaisesRegex(LiveGraspFault, "fault_locked"):
            self.session.lock()

    def test_ready_is_not_a_mode_and_alignment_is(self) -> None:
        self.assertNotIn("GRASP_READY", LiveGraspMode.__members__)
        self.assertIn("GRASP_ALIGN", LiveGraspMode.__members__)


if __name__ == "__main__":
    unittest.main()
