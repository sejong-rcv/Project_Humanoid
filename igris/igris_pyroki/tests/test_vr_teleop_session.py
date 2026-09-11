from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import FIXED_SDK_INDICES
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.realtime.home import HomeDetectorConfig, RobotHomeDetector, SDK_GUI_HOME_Q
from igris_pyroki.realtime.neutral import MountConfiguration, NeutralMapperConfig
from igris_pyroki.realtime.teleop import (
    ReadOnlyVRTeleopSession,
    VRTeleopConfig,
    VRTeleopState,
)
from igris_pyroki.realtime.tracker_packet import (
    TrackedPose,
    TrackerPacket,
    TrackerRole,
)
from igris_pyroki.realtime.zmq_transport import TrackerReceive
from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult
from igris_pyroki.robot.types import LowStateSnapshot


class FakeIK:
    def __init__(self) -> None:
        self._default = RobotConfiguration.from_sdk(SDK_GUI_HOME_Q)
        self.fail = False

    def reset(self, configuration: RobotConfiguration) -> None:
        self._default = configuration

    def default_configuration(self) -> RobotConfiguration:
        return self._default

    def warmup(self, configuration: RobotConfiguration) -> None:
        self.reset(configuration)

    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses:
        return UpperBodyPoses(
            Pose([0.0, 0.0, 0.35], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.30, 0.30, 0.20], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.30, -0.30, 0.20], [1.0, 0.0, 0.0, 0.0]),
        )

    def solve(self, configuration, targets) -> UpperBodyIKResult:
        q = configuration.q_sdk.copy()
        q[15] = targets.left.position[0] - 0.30
        diagnostics = UpperBodyDiagnostics(
            0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02
        )
        return UpperBodyIKResult(
            RobotConfiguration.from_sdk(q),
            not self.fail,
            True,
            ("ik_failed",) if self.fail else (),
            diagnostics,
        )


class ImmediateIKSession:
    def __init__(self, ik, *, on_result, on_processed, **kwargs) -> None:
        self.ik = ik
        self.on_result = on_result
        self.on_processed = on_processed
        self.started = False
        self.closed = 0
        self.joined = 0

    def start(self) -> None:
        self.ik.warmup(self.ik.default_configuration())
        self.started = True

    def publish(self, sample) -> None:
        result = self.ik.solve(sample.reference, sample.targets)
        self.on_processed(sample, result)
        if result.success:
            self.on_result(sample, result)

    def close(self) -> None:
        self.closed += 1

    def join(self, timeout=None) -> None:
        self.joined += 1


class MemoryRecorder:
    def __init__(self) -> None:
        self.trackers = []
        self.ik = []
        self.generated = []
        self.closed = 0

    def record_tracker(self, value) -> None:
        self.trackers.append(value)

    def record_ik(self, sample, result) -> None:
        self.ik.append((sample, result))

    def record_generated(self, value) -> None:
        self.generated.append(value)

    def close(self, summary):
        self.closed += 1
        return None


def _packet(
    sequence: int,
    *,
    timestamp_ns: int,
    session_id: str = "session-a",
    left_x: float = 0.0,
    left_serial: str = "l",
) -> TrackerPacket:
    trackers = (
        TrackedPose(TrackerRole.CHEST, "c", True, Pose([0.0, 0.0, 1.0], [1, 0, 0, 0])),
        TrackedPose(TrackerRole.LEFT_WRIST, left_serial, True, Pose([left_x, 0.3, 1.0], [1, 0, 0, 0])),
        TrackedPose(TrackerRole.RIGHT_WRIST, "r", True, Pose([0.0, -0.3, 1.0], [1, 0, 0, 0])),
    )
    return TrackerPacket(1, sequence, timestamp_ns, timestamp_ns + 100, "standing", session_id, trackers)


def _receive(sequence: int, *, timestamp_ns: int, **kwargs) -> TrackerReceive:
    packet = _packet(sequence, timestamp_ns=timestamp_ns, **kwargs)
    return TrackerReceive(packet, received_at_ns=0, bridge_age_ns=100, session_changed=False)


class VRTeleopSessionTest(unittest.TestCase):
    def make_session(self) -> tuple[ReadOnlyVRTeleopSession, FakeIK, MemoryRecorder]:
        ik = FakeIK()
        recorder = MemoryRecorder()
        session = ReadOnlyVRTeleopSession(
            ik,
            MountConfiguration.identity(chest_serial="c", left_serial="l", right_serial="r"),
            config=VRTeleopConfig(source_stale_ns=50_000_000, source_timeout_ns=150_000_000),
            home_detector=RobotHomeDetector(HomeDetectorConfig(0.03, 0.02, 0.5, 0.5)),
            mapper_config=NeutralMapperConfig(capture_duration_s=2.0, max_position_jump_m=1.0),
            recorder=recorder,
            ik_session_factory=ImmediateIKSession,
            clock_ns=lambda: 0,
            run_target_thread=False,
        )
        return session, ik, recorder

    def feed_home(self, session: ReadOnlyVRTeleopSession) -> None:
        for index in range(11):
            session.on_lowstate(LowStateSnapshot(SDK_GUI_HOME_Q, index * 0.1))

    def feed_trackers(self, session: ReadOnlyVRTeleopSession) -> None:
        for index in range(181):
            session.on_tracker_receive(
                _receive(index, timestamp_ns=int(index * 1.0e9 / 90.0))
            )

    def running_session(self):
        session, ik, recorder = self.make_session()
        session.start()
        self.feed_home(session)
        session.capture_robot_neutral()
        self.feed_trackers(session)
        session.capture_vr_neutral()
        session.start_preview()
        return session, ik, recorder

    def test_session_requires_robot_then_vr_neutral_before_preview(self) -> None:
        session, _, _ = self.make_session()
        session.start()
        self.feed_home(session)
        self.assertIs(session.status().state, VRTeleopState.HOME_READY)
        session.capture_robot_neutral()
        self.feed_trackers(session)
        session.capture_vr_neutral()
        self.assertIs(session.status().state, VRTeleopState.PREVIEW_READY)
        session.start_preview()
        self.assertIs(session.status().state, VRTeleopState.PREVIEW_RUNNING)
        self.assertFalse(hasattr(session, "activate"))
        self.assertFalse(hasattr(session, "submit_lowcmd"))
        session.close()

    def test_timeout_fault_locks_and_fresh_tracking_does_not_resume(self) -> None:
        session, _, _ = self.running_session()
        session.poll(now_ns=151_000_000)
        self.assertIs(session.status().state, VRTeleopState.VR_FAULT_LOCKED)
        self.assertEqual(session.status().fault_reason, "tracker_timeout")
        session.on_tracker_receive(_receive(181, timestamp_ns=2_160_000_000))
        self.assertIs(session.status().state, VRTeleopState.VR_FAULT_LOCKED)
        session.close()

    def test_session_change_invalidates_vr_neutral(self) -> None:
        session, _, _ = self.running_session()
        changed = TrackerReceive(
            _packet(0, timestamp_ns=2_010_000_000, session_id="session-b"),
            2_010_000_000,
            100,
            True,
        )
        session.on_tracker_receive(changed)
        self.assertEqual(session.status().fault_reason, "tracker_session_changed")
        self.assertFalse(session.status().vr_capture_complete)
        session.close()

    def test_serial_role_change_invalidates_vr_neutral(self) -> None:
        session, _, _ = self.running_session()
        session.on_tracker_receive(
            _receive(181, timestamp_ns=2_010_000_000, left_serial="other")
        )
        self.assertEqual(session.status().fault_reason, "tracker_serial_mismatch")
        self.assertFalse(session.status().vr_capture_complete)
        session.close()

    def test_reverse_sequence_is_diagnostic_only(self) -> None:
        session, _, _ = self.running_session()
        session.on_tracker_receive(_receive(179, timestamp_ns=2_010_000_000))
        self.assertIs(session.status().state, VRTeleopState.PREVIEW_RUNNING)
        self.assertEqual(session.status().diagnostic_text, "reverse_sequence")
        session.close()

    def test_workspace_rejection_holds_last_target(self) -> None:
        session, _, _ = self.running_session()
        session.on_tracker_receive(_receive(181, timestamp_ns=2_010_000_000, left_x=0.01))
        before = session.tick(now_ns=10_000_000)
        session.on_tracker_receive(_receive(182, timestamp_ns=2_020_000_000, left_x=0.50))
        after = session.tick(now_ns=20_000_000)
        self.assertIn("left_workspace", session.status().diagnostic_text)
        np.testing.assert_array_equal(after.configuration.q_sdk, before.configuration.q_sdk)
        session.close()

    def test_ik_failure_holds_last_target(self) -> None:
        session, ik, _ = self.running_session()
        ik.fail = True
        session.on_tracker_receive(_receive(181, timestamp_ns=2_010_000_000, left_x=0.01))
        generated = session.tick(now_ns=10_000_000)
        self.assertEqual(session.status().diagnostic_text, "ik_failed")
        np.testing.assert_allclose(
            generated.configuration.q_sdk,
            SDK_GUI_HOME_Q,
            atol=1.0e-15,
        )
        session.close()

    def test_close_joins_once(self) -> None:
        session, _, recorder = self.running_session()
        worker = session.ik_session
        session.close()
        session.close()
        self.assertEqual(worker.closed, 1)
        self.assertEqual(worker.joined, 1)
        self.assertEqual(recorder.closed, 1)

    def test_receive_after_close_is_ignored_without_recording(self) -> None:
        session, _, recorder = self.running_session()
        session.close()
        recorded = len(recorder.trackers)

        session.on_tracker_receive(_receive(181, timestamp_ns=2_010_000_000))

        self.assertEqual(len(recorder.trackers), recorded)

    def test_every_generated_snapshot_preserves_fixed_axes(self) -> None:
        session, _, _ = self.running_session()
        session.on_tracker_receive(_receive(181, timestamp_ns=2_010_000_000, left_x=0.02))
        generated = session.tick(now_ns=10_000_000)
        np.testing.assert_array_equal(
            generated.configuration.q_sdk[FIXED_SDK_INDICES],
            SDK_GUI_HOME_Q[FIXED_SDK_INDICES],
        )
        session.close()


if __name__ == "__main__":
    unittest.main()
