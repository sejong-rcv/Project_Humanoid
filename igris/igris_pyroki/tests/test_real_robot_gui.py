from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki import BimanualIK
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.robot import (
    CommandFrame,
    ControlState,
    LowStateSnapshot,
    MotionState,
    MotionStatus,
    SessionStatus,
)


class FakeMotion:
    def __init__(self) -> None:
        self.state = MotionState.HOLD
        self.plan_count = 0
        self.execute_count = 0
        self.close_count = 0

    def status(self) -> MotionStatus:
        return MotionStatus(
            self.state, 1.0 if self.state is MotionState.PREVIEW_READY else 0.0,
            1, (), None, None, None, None, None, None
        )

    def set_spec(self, spec, limits) -> None:
        self.state = MotionState.HOLD

    def start_plan(self) -> None:
        self.plan_count += 1
        self.state = MotionState.PREVIEW_READY

    def planned_trajectory(self):
        return None

    def execute(self) -> None:
        self.execute_count += 1
        self.state = MotionState.EXECUTING

    def freeze(self) -> None:
        self.state = MotionState.ABORTED

    def return_to_capture(self) -> None:
        self.state = MotionState.RETURNING

    def release_control(self) -> None:
        return None

    def poll(self) -> None:
        return None

    def close(self) -> None:
        self.close_count += 1


class FakeSession:
    def __init__(self, q: np.ndarray, *, enable_lowcmd: bool = True) -> None:
        self.enable_lowcmd = enable_lowcmd
        self.state = ControlState.MONITOR
        self.lowstate = LowStateSnapshot(q, 1.0)
        self.frame = CommandFrame(q, np.zeros(31), np.zeros(31), np.ones(31), np.ones(31))
        self.submitted = []
        self.poll_count = 0
        self.capture_count = 0
        self.activate_count = 0
        self.freeze_count = 0
        self.reset_count = 0
        self.close_count = 0

    def status(self) -> SessionStatus:
        blockers = ()
        if not self.enable_lowcmd and self.state in (
            ControlState.MONITOR,
            ControlState.CAPTURED,
            ControlState.READY,
        ):
            blockers = ("lowcmd_disabled",)
        return SessionStatus(self.state, blockers, None, 0.01, 0.01, 12, 7, 3)

    def poll(self) -> None:
        self.poll_count += 1

    def latest_lowstate(self) -> LowStateSnapshot:
        return self.lowstate

    def latest_command_frame(self) -> CommandFrame:
        return self.frame

    def submit_ik(self, result) -> bool:
        self.submitted.append(result)
        self.frame = CommandFrame(
            result.q_sdk,
            self.frame.dq,
            self.frame.tau,
            self.frame.kp,
            self.frame.kd,
        )
        return self.state is ControlState.ACTIVE and result.success

    def capture(self) -> None:
        self.capture_count += 1

    def activate(self) -> None:
        self.activate_count += 1

    def freeze_arms(self) -> None:
        self.freeze_count += 1

    def reset_fault(self) -> None:
        self.reset_count += 1

    def close(self) -> None:
        self.close_count += 1


class RealRobotGuiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = BimanualIK()
        cls.q0 = cls.ik.default_configuration().q_sdk

    def test_controls_follow_guarded_session_state_and_never_claim_estop(self) -> None:
        from igris_pyroki.gui import RealRobotViewer

        session = FakeSession(self.q0)
        viewer = RealRobotViewer(self.ik, session, port=0)
        try:
            viewer.tick()
            self.assertFalse(viewer.capture.disabled)
            self.assertTrue(viewer.activate.disabled)
            self.assertTrue(viewer.freeze.disabled)
            self.assertIn("fixed q error=", viewer.stream.value)

            session.state = ControlState.READY
            viewer.tick()
            self.assertFalse(viewer.activate.disabled)
            session.state = ControlState.ACTIVE
            viewer.tick()
            self.assertFalse(viewer.freeze.disabled)

            self.assertIn("Freeze", viewer.control_labels)
            self.assertNotIn("E-stop", viewer.control_labels)
            self.assertNotIn("Emergency stop", viewer.control_labels)
            self.assertIn("publish=12", viewer.stream.value)
            self.assertIn("misses=7", viewer.stream.value)
            self.assertIn("recent misses=3", viewer.stream.value)
        finally:
            viewer.close()

    def test_monitor_only_keeps_activate_disabled_when_ready(self) -> None:
        from igris_pyroki.gui import RealRobotViewer

        session = FakeSession(self.q0, enable_lowcmd=False)
        session.state = ControlState.READY
        viewer = RealRobotViewer(self.ik, session, port=0)
        try:
            viewer.tick()
            self.assertTrue(viewer.activate.disabled)
            self.assertIn("lowcmd_disabled", viewer.blockers.value)
        finally:
            viewer.close()

    def test_measured_robot_tracks_latest_lowstate_joint_positions(self) -> None:
        from igris_pyroki.gui import RealRobotViewer

        session = FakeSession(self.q0)
        viewer = RealRobotViewer(self.ik, session, port=0)
        updates: list[np.ndarray] = []
        viewer.actual.update_cfg = lambda values: updates.append(np.asarray(values).copy())
        measured = self.q0.copy()
        measured[15] += 0.03
        session.lowstate = LowStateSnapshot(measured, 2.0)
        try:
            viewer.tick()
            expected = self.ik.to_pyroki(RobotConfiguration.from_sdk(measured))
            np.testing.assert_allclose(updates[-1], expected)
            self.assertIn("Measured (LowState)", viewer.visuals.value)
            self.assertIn("Commanded (LowCmd)", viewer.visuals.value)
        finally:
            viewer.close()

    def test_successful_target_is_preview_only_and_workspace_rejection_stays_passive(self) -> None:
        from igris_pyroki.gui import RealRobotViewer

        session = FakeSession(self.q0)
        session.state = ControlState.ACTIVE
        viewer = RealRobotViewer(self.ik, session, port=0)
        try:
            result = viewer.solve_once()
            self.assertIsNotNone(result)
            self.assertTrue(result.success, result.reasons)
            self.assertEqual(len(session.submitted), 0)
            self.assertEqual(viewer.ik_status.value, "SOLVED")

            viewer.left.position = (3.0, 3.0, 3.0)
            blocked = viewer.solve_once()
            self.assertIsNone(blocked)
            self.assertEqual(len(session.submitted), 0)
            self.assertEqual(viewer.ik_status.value, "WORKSPACE_BLOCKED")
            self.assertIn("left_", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_execute_enablement_requires_active_preview_and_zero_recent_misses(self) -> None:
        from igris_pyroki.gui import RealRobotViewer

        session = FakeSession(self.q0)
        motion = FakeMotion()
        viewer = RealRobotViewer(self.ik, session, motion=motion, port=0)
        try:
            session.state = ControlState.ACTIVE
            motion.state = MotionState.PREVIEW_READY
            session.status = lambda: SessionStatus(
                session.state, (), None, 0.01, 0.01, 12, 0, 0, 100.0
            )
            viewer.tick()
            self.assertFalse(viewer.execute_button.disabled)
            session.status = lambda: SessionStatus(
                session.state, (), None, 0.01, 0.01, 12, 1, 1, 100.0
            )
            viewer.tick()
            self.assertTrue(viewer.execute_button.disabled)
        finally:
            viewer.close()

    def test_close_stops_server_and_session_once(self) -> None:
        from igris_pyroki.gui import RealRobotViewer

        session = FakeSession(self.q0)
        viewer = RealRobotViewer(self.ik, session, port=0)
        viewer.close()
        viewer.close()
        self.assertEqual(session.close_count, 1)


if __name__ == "__main__":
    unittest.main()
