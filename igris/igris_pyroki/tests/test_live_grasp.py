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

    @staticmethod
    def _key(configuration: RobotConfiguration) -> bytes:
        return configuration.q_sdk.tobytes()

    def default_configuration(self) -> RobotConfiguration:
        return self._default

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
        return WaistAssistIKResult(
            configuration=candidate,
            success=True,
            collision_free=True,
            reasons=(),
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
) -> LiveGraspInput:
    timestamp = 1.0 + sequence * 0.01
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

    def test_lock_is_rejected_before_grasp_ready(self) -> None:
        blocked = self.session.update(
            make_input(
                self.nominal,
                2,
                left_delta=(0.20, 0.0, 0.0),
                right_delta=(0.20, 0.0, 0.0),
            )
        )

        self.assertIs(blocked.mode, LiveGraspMode.HAND_TELEOP)
        self.assertIn("left_grasp_position", blocked.diagnostics.lock_blockers)
        with self.assertRaisesRegex(LiveGraspFault, "grasp_not_ready"):
            self.session.lock()

    def test_ready_lock_has_zero_first_step_jump_and_stops_independent_ownership(self) -> None:
        ready_input = make_input(self.nominal, 2)
        ready = self.session.update(ready_input)

        self.assertIs(ready.mode, LiveGraspMode.GRASP_READY)
        locked = self.session.lock()
        np.testing.assert_array_equal(
            locked.configuration.q_sdk, ready.configuration.q_sdk
        )
        calls_before = self.ik.solve_calls
        first = self.session.update(make_input(self.nominal, 3))
        np.testing.assert_array_equal(
            first.configuration.q_sdk, locked.configuration.q_sdk
        )
        self.assertIs(first.mode, LiveGraspMode.OBJECT_TELEOP)
        self.assertEqual(self.ik.solve_calls, calls_before + 1)
        self.assertEqual(self.ik.last_palm_facing_weight, 0.0)

    def test_blocked_object_update_retains_complete_last_success(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        accepted = self.session.update(
            make_input(
                self.nominal,
                3,
                left_delta=(0.01, 0.0, 0.0),
                right_delta=(0.01, 0.0, 0.0),
                object_delta=(0.01, 0.0, 0.0),
            )
        )
        blocked = self.session.update(
            make_input(
                self.nominal,
                4,
                left_delta=(0.08, 0.0, 0.0),
                right_delta=(-0.08, 0.0, 0.0),
            )
        )

        self.assertTrue(accepted.success)
        self.assertFalse(blocked.success)
        self.assertIs(blocked.mode, LiveGraspMode.OBJECT_TELEOP)
        self.assertIn(
            "operator_closure_position", blocked.diagnostics.command_reasons
        )
        np.testing.assert_array_equal(
            blocked.configuration.q_sdk, accepted.configuration.q_sdk
        )
        np.testing.assert_array_equal(
            blocked.desired_object.position, accepted.desired_object.position
        )

    def test_unlock_recenters_independent_hands_without_jump(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()
        moved_input = make_input(
            self.nominal,
            3,
            left_delta=(0.01, 0.0, 0.0),
            right_delta=(0.01, 0.0, 0.0),
            object_delta=(0.01, 0.0, 0.0),
        )
        locked = self.session.update(moved_input)

        unlocked = self.session.unlock()
        np.testing.assert_array_equal(
            unlocked.configuration.q_sdk, locked.configuration.q_sdk
        )
        first = self.session.update(
            make_input(
                self.nominal,
                4,
                left_delta=(0.01, 0.0, 0.0),
                right_delta=(0.01, 0.0, 0.0),
                object_delta=(0.01, 0.0, 0.0),
            )
        )
        np.testing.assert_array_equal(
            first.configuration.q_sdk, locked.configuration.q_sdk
        )
        self.assertIs(first.mode, LiveGraspMode.GRASP_READY)

    def test_changed_vr_session_fault_locks_without_auto_unlock(self) -> None:
        self.session.update(make_input(self.nominal, 2))
        self.session.lock()

        faulted = self.session.update(
            make_input(self.nominal, 3, vr_session="viser-vr-2")
        )

        self.assertFalse(faulted.success)
        self.assertIs(faulted.mode, LiveGraspMode.FAULT_LOCKED)
        self.assertIn("vr_session_changed", faulted.diagnostics.command_reasons)
        with self.assertRaisesRegex(LiveGraspFault, "fault_locked"):
            self.session.lock()


if __name__ == "__main__":
    unittest.main()
