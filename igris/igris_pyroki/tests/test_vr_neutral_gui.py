from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.realtime.home import HomeState, SDK_GUI_HOME_Q
from igris_pyroki.realtime.target_generator import GeneratedTarget
from igris_pyroki.realtime.teleop import VRTeleopState, VRTeleopStatus
from igris_pyroki.realtime.tracker_packet import (
    TrackedPose,
    TrackerPacket,
    TrackerRole,
)
from igris_pyroki.realtime.zmq_transport import TrackerReceive
from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult
from igris_pyroki.robot.types import LowStateSnapshot
from igris_pyroki.solver import BimanualIK
from igris_pyroki.gui.vr_neutral import VRNeutralViewer


def _status(state: VRTeleopState) -> VRTeleopStatus:
    return VRTeleopStatus(
        state=state,
        blockers=(),
        fault_reason=None,
        robot_home_state=HomeState.HOME_READY,
        tracker_summary="session=a sequence=3 valid=3/3",
        vr_capture_complete=state in (
            VRTeleopState.PREVIEW_READY,
            VRTeleopState.PREVIEW_RUNNING,
        ),
        diagnostic_text="ready",
        latest_lowstate=None,
        latest_ik=None,
        latest_generated=None,
    )


def _receive() -> TrackerReceive:
    trackers = tuple(
        TrackedPose(
            role,
            role.value,
            True,
            BimanualIKViewerTest.ik.forward_upper_body(
                RobotConfiguration.from_sdk(SDK_GUI_HOME_Q)
            ).torso,
        )
        for role in TrackerRole
    )
    packet = TrackerPacket(1, 3, 0, 1_000_000, "standing", "a", trackers)
    return TrackerReceive(packet, 2_000_000, 1_000_000, False)


class FakeSession:
    def __init__(self, status: VRTeleopStatus) -> None:
        self.current = status
        self.close_count = 0
        self.poll_count = 0
        self.reset_count = 0
        self.progress = 0.0
        self.receive: TrackerReceive | None = None

    def status(self) -> VRTeleopStatus:
        return self.current

    def poll(self) -> None:
        self.poll_count += 1

    def capture_robot_neutral(self) -> None:
        pass

    def begin_vr_neutral_capture(self) -> None:
        pass

    def capture_vr_neutral(self) -> None:
        pass

    def start_preview(self) -> None:
        pass

    def reset_calibration(self) -> None:
        self.reset_count += 1
        self.current = _status(VRTeleopState.WAITING_FOR_ROBOT_HOME)

    def vr_capture_progress(self) -> float:
        return self.progress

    def latest_tracker_receive(self) -> TrackerReceive | None:
        return self.receive

    def close(self) -> None:
        self.close_count += 1


class BimanualIKViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ik = BimanualIK()

    def test_viewer_has_no_lowcmd_controls_and_gates_neutral_buttons(self) -> None:
        session = FakeSession(_status(VRTeleopState.WAITING_FOR_ROBOT_HOME))
        viewer = VRNeutralViewer(self.ik, session, port=0)
        try:
            labels = viewer.control_labels
            self.assertIn("Capture robot neutral", labels)
            self.assertIn("Capture VR neutral", labels)
            self.assertIn("Start preview", labels)
            self.assertNotIn("Activate", labels)
            self.assertNotIn("Execute", labels)
            self.assertNotIn("LowCmd", labels)
            self.assertTrue(viewer.capture_robot.disabled)
            session.current = _status(VRTeleopState.HOME_READY)
            viewer.tick()
            self.assertFalse(viewer.capture_robot.disabled)
        finally:
            viewer.close()

    def test_tracker_capture_displays_two_second_progress(self) -> None:
        session = FakeSession(_status(VRTeleopState.VR_NEUTRAL_CAPTURING))
        session.progress = 0.5
        viewer = VRNeutralViewer(self.ik, session, port=0)
        try:
            viewer.tick()
            self.assertIn("1.00 / 2.00 s", viewer.tracker_state.value)
            self.assertTrue(viewer.capture_vr.disabled)
            session.progress = 1.0
            viewer.tick()
            self.assertFalse(viewer.capture_vr.disabled)
        finally:
            viewer.close()

    def test_tick_updates_measured_ik_and_generated_robots(self) -> None:
        configuration = RobotConfiguration.from_sdk(SDK_GUI_HOME_Q)
        diagnostics = UpperBodyDiagnostics(
            0.004, 0.0, 0.0, 0.001, 0.002, 0.01, 0.02, 0.03
        )
        ik_result = UpperBodyIKResult(configuration, True, True, (), diagnostics)
        generated = GeneratedTarget(configuration, np.zeros(31), 3, 2_000_000, 4_000_000, False)
        status = replace(
            _status(VRTeleopState.PREVIEW_RUNNING),
            latest_lowstate=LowStateSnapshot(SDK_GUI_HOME_Q, 1.0),
            latest_ik=ik_result,
            latest_generated=generated,
        )
        session = FakeSession(status)
        session.receive = _receive()
        viewer = VRNeutralViewer(self.ik, session, port=0)
        measured_updates, ik_updates, generated_updates = [], [], []
        viewer.measured.update_cfg = measured_updates.append
        viewer.ik_preview.update_cfg = ik_updates.append
        viewer.generated.update_cfg = generated_updates.append
        try:
            viewer.tick()
            self.assertTrue(measured_updates)
            self.assertTrue(ik_updates)
            self.assertTrue(generated_updates)
            self.assertIn("lower-bound age=", viewer.diagnostics.value)
            self.assertIn("solve=", viewer.diagnostics.value)
            self.assertIn("generator lag=", viewer.diagnostics.value)
        finally:
            viewer.close()

    def test_fault_lock_disables_preview_controls_and_reset_requires_both_neutrals(self) -> None:
        status = replace(
            _status(VRTeleopState.VR_FAULT_LOCKED),
            blockers=("tracker_timeout",),
            fault_reason="tracker_timeout",
            vr_capture_complete=True,
        )
        session = FakeSession(status)
        viewer = VRNeutralViewer(self.ik, session, port=0)
        try:
            viewer.tick()
            self.assertTrue(viewer.capture_robot.disabled)
            self.assertTrue(viewer.begin_vr_capture.disabled)
            self.assertTrue(viewer.capture_vr.disabled)
            self.assertTrue(viewer.start_preview.disabled)
            session.reset_calibration()
            viewer.tick()
            self.assertFalse(session.current.vr_capture_complete)
            self.assertIs(
                session.current.state, VRTeleopState.WAITING_FOR_ROBOT_HOME
            )
        finally:
            viewer.close()

    def test_close_stops_server_and_session_once(self) -> None:
        session = FakeSession(_status(VRTeleopState.HOME_READY))
        viewer = VRNeutralViewer(self.ik, session, port=0)
        viewer.close()
        viewer.close()
        self.assertEqual(session.close_count, 1)


if __name__ == "__main__":
    unittest.main()
