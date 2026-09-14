from __future__ import annotations

from collections.abc import Callable
import threading
import unittest

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.result import IKResult
from igris_pyroki.robot import (
    CommandFrame,
    ControlState,
    LowCmdSnapshot,
    LowStateSnapshot,
    RobotControlConfig,
)


class FakeClock:
    def __init__(self, initial: float = 1.0) -> None:
        self.value = initial

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class FakeTransport:
    def __init__(self) -> None:
        self.on_lowcmd: Callable[[LowCmdSnapshot], None] | None = None
        self.on_lowstate: Callable[[LowStateSnapshot], None] | None = None
        self.events: list[str] = []
        self.frames: list[CommandFrame] = []
        self.smoothing_values: list[float] = []
        self.command_timeout_s: float | None = None
        self.publish_count = 0
        self.deadline_misses = 0
        self.close_count = 0
        self.update_error: Exception | None = None
        self.during_start: Callable[[], None] | None = None
        self.block_next_update = False
        self.update_entered = threading.Event()
        self.release_update = threading.Event()
        self.stop_error: Exception | None = None
        self.subscribers_running = True

    def start(self, on_lowcmd, on_lowstate) -> None:
        self.events.append("start")
        self.on_lowcmd = on_lowcmd
        self.on_lowstate = on_lowstate

    def stop_command_capture(self) -> None:
        self.events.append("stop_capture")

    def prepare_stream(self, frame: CommandFrame, command_timeout_s: float) -> None:
        self.events.append("prepare_stream")
        self.frames.append(frame)
        self.command_timeout_s = command_timeout_s

    def start_stream(self, frame: CommandFrame, command_timeout_s: float) -> None:
        self.events.append("start_stream")
        self.frames.append(frame)
        self.command_timeout_s = command_timeout_s
        if self.during_start is not None:
            self.during_start()

    def update_stream(self, frame: CommandFrame, smoothing_seconds: float) -> None:
        if self.update_error is not None:
            raise self.update_error
        if self.block_next_update:
            self.block_next_update = False
            self.update_entered.set()
            if not self.release_update.wait(timeout=2.0):
                raise RuntimeError("test update release timed out")
        self.events.append("update_stream")
        self.frames.append(frame)
        self.smoothing_values.append(smoothing_seconds)

    def stream_counts(self) -> tuple[int, int]:
        return self.publish_count, self.deadline_misses

    def stop_stream(self) -> None:
        if self.stop_error is not None:
            raise self.stop_error
        self.events.append("stop_stream")

    def close(self) -> None:
        self.close_count += 1
        self.events.append("close")


def valid_command(now: float, *, modes=None, q=None, dq=None, tau=None) -> LowCmdSnapshot:
    zeros = np.zeros(31)
    return LowCmdSnapshot(
        zeros if q is None else q,
        zeros if dq is None else dq,
        zeros if tau is None else tau,
        np.arange(31, dtype=np.float64) + 30.0,
        np.arange(31, dtype=np.float64) + 40.0,
        np.ones(5) if modes is None else modes,
        now,
        3,
    )


def valid_state(now: float, q=None) -> LowStateSnapshot:
    return LowStateSnapshot(np.zeros(31) if q is None else q, now)


def ik_result(q: np.ndarray, *, success: bool = True) -> IKResult:
    return IKResult(
        RobotConfiguration.from_sdk(q),
        success,
        True,
        () if success else ("position_residual",),
    )


def make_session(*, enable_lowcmd: bool = True):
    from igris_pyroki.robot import RealRobotSession

    clock = FakeClock()
    transport = FakeTransport()
    session = RealRobotSession(
        transport,
        config=RobotControlConfig(publisher_warmup_s=0.0),
        enable_lowcmd=enable_lowcmd,
        clock=clock,
    )
    session.start()
    return session, transport, clock


def captured_session(*, enable_lowcmd: bool = True):
    session, transport, clock = make_session(enable_lowcmd=enable_lowcmd)
    session.on_lowcmd(valid_command(clock()))
    session.on_lowstate(valid_state(clock()))
    session.capture()
    return session, transport, clock


def ready_session(*, enable_lowcmd: bool = True):
    session, transport, clock = captured_session(enable_lowcmd=enable_lowcmd)
    clock.advance(0.26)
    session.on_lowstate(valid_state(clock()))
    session.poll()
    return session, transport, clock


def active_session():
    session, transport, clock = ready_session(enable_lowcmd=True)
    session.activate()
    return session, transport, clock


class RobotSessionTest(unittest.TestCase):
    def test_submit_arm_configuration_preserves_every_frozen_field(self) -> None:
        session, transport, clock = active_session()
        captured = session.latest_command_frame()
        assert captured is not None
        target = captured.q.copy()
        target[ARM_SDK_INDICES] += 0.01
        clock.advance(0.10)

        self.assertTrue(
            session.submit_arm_configuration(RobotConfiguration.from_sdk(target))
        )

        frame = transport.frames[-1]
        np.testing.assert_array_equal(
            frame.q[FIXED_SDK_INDICES], captured.q[FIXED_SDK_INDICES]
        )
        np.testing.assert_array_equal(frame.kp, captured.kp)
        np.testing.assert_array_equal(frame.kd, captured.kd)
        np.testing.assert_array_equal(frame.dq[FIXED_SDK_INDICES], captured.dq[FIXED_SDK_INDICES])

    def test_release_requires_capture_return_and_stops_only_stream(self) -> None:
        session, transport, clock = active_session()
        target = np.zeros(31)
        target[ARM_SDK_INDICES] = 0.02
        clock.advance(0.10)
        self.assertTrue(
            session.submit_arm_configuration(RobotConfiguration.from_sdk(target))
        )
        session.on_lowstate(valid_state(clock(), q=target))

        with self.assertRaisesRegex(RuntimeError, "capture"):
            session.release_control()

        clock.advance(0.10)
        self.assertTrue(
            session.submit_arm_configuration(
                RobotConfiguration.from_sdk(np.zeros(31))
            )
        )
        session.on_lowstate(valid_state(clock()))
        session.release_control()

        self.assertEqual(session.status().state, ControlState.RELEASED)
        self.assertEqual(transport.events[-1], "stop_stream")
        self.assertTrue(transport.subscribers_running)
        self.assertFalse(
            session.submit_arm_configuration(RobotConfiguration.from_sdk(target))
        )
        session.on_lowstate(valid_state(clock(), q=np.full(31, 0.001)))
        np.testing.assert_allclose(session.latest_lowstate().q_joint, 0.001)  # type: ignore[union-attr]

    def test_release_failure_fault_locks_and_tracking_must_be_safe(self) -> None:
        session, transport, clock = active_session()
        session.on_lowstate(valid_state(clock(), q=np.full(31, 0.06)))
        with self.assertRaisesRegex(RuntimeError, "tracking"):
            session.release_control()

        session.on_lowstate(valid_state(clock()))
        transport.stop_error = RuntimeError("native stop failed")
        with self.assertRaisesRegex(RuntimeError, "native stop"):
            session.release_control()
        self.assertEqual(session.status().state, ControlState.FAULT_LOCKED)
        self.assertEqual(session.status().fault_reason, "stream_release_failed")

    def test_status_reports_one_second_native_publish_rate(self) -> None:
        session, transport, clock = active_session()
        session.poll()
        transport.publish_count += 100
        clock.advance(1.0)
        session.on_lowstate(valid_state(clock()))
        session.poll()

        self.assertAlmostEqual(session.status().publish_rate_hz or 0.0, 100.0)

    def test_capture_accessors_report_owned_snapshot_and_arm_error(self) -> None:
        session, _, _ = active_session()
        captured = session.captured_configuration()
        self.assertIsInstance(captured, RobotConfiguration)
        np.testing.assert_array_equal(captured.q_sdk, np.zeros(31))  # type: ignore[union-attr]
        self.assertEqual(session.capture_arm_error_rad(), 0.0)
    def test_capture_prepares_without_publishing_and_warmup_blocks_ready(self) -> None:
        from igris_pyroki.robot import RealRobotSession

        clock = FakeClock()
        transport = FakeTransport()
        session = RealRobotSession(
            transport,
            config=RobotControlConfig(publisher_warmup_s=5.0),
            enable_lowcmd=True,
            clock=clock,
        )
        session.start()
        session.on_lowcmd(valid_command(clock()))
        session.on_lowstate(valid_state(clock()))

        session.capture()

        self.assertEqual(transport.events[-1], "prepare_stream")
        self.assertNotIn("start_stream", transport.events)
        self.assertEqual(transport.publish_count, 0)
        clock.advance(0.26)
        session.on_lowstate(valid_state(clock()))
        session.poll()
        self.assertEqual(session.status().state, ControlState.CAPTURED)
        self.assertIn("stream_not_warmed_up", session.status().blockers)

        clock.advance(4.75)
        session.on_lowstate(valid_state(clock()))
        session.poll()
        self.assertEqual(session.status().state, ControlState.READY)

    def test_monitor_only_capture_never_prepares_a_publisher(self) -> None:
        session, transport, clock = make_session(enable_lowcmd=False)
        session.on_lowcmd(valid_command(clock()))
        session.on_lowstate(valid_state(clock()))

        session.capture()

        self.assertNotIn("prepare_stream", transport.events)

    def test_capture_requires_command_and_recent_state_then_waits_for_quiet(self) -> None:
        session, _, clock = make_session()
        with self.assertRaisesRegex(RuntimeError, "LowCmd"):
            session.capture()
        session.on_lowcmd(valid_command(clock()))
        with self.assertRaisesRegex(RuntimeError, "LowState"):
            session.capture()
        session.on_lowstate(valid_state(clock()))

        session.capture()
        self.assertEqual(session.status().state, ControlState.CAPTURED)
        clock.advance(0.24)
        session.poll()
        self.assertEqual(session.status().state, ControlState.CAPTURED)
        clock.advance(0.02)
        session.on_lowstate(valid_state(clock()))
        session.poll()
        self.assertEqual(session.status().state, ControlState.READY)

    def test_new_source_command_resets_quiet_timer_and_ready_state(self) -> None:
        session, _, clock = captured_session()
        clock.advance(0.20)
        session.on_lowcmd(valid_command(clock()))
        clock.advance(0.10)
        session.on_lowstate(valid_state(clock()))
        session.poll()
        self.assertEqual(session.status().state, ControlState.CAPTURED)
        clock.advance(0.16)
        session.on_lowstate(valid_state(clock()))
        session.poll()
        self.assertEqual(session.status().state, ControlState.READY)
        session.on_lowcmd(valid_command(clock()))
        self.assertEqual(session.status().state, ControlState.CAPTURED)

    def test_capture_rejects_non_pjs_and_position_mismatch(self) -> None:
        session, _, clock = make_session()
        session.on_lowcmd(valid_command(clock(), modes=[1, 1, 0, 1, 1]))
        session.on_lowstate(valid_state(clock()))
        with self.assertRaisesRegex(RuntimeError, "PJS"):
            session.capture()

        session, _, clock = make_session()
        session.on_lowcmd(valid_command(clock()))
        session.on_lowstate(valid_state(clock(), q=np.ones(31)))
        with self.assertRaisesRegex(RuntimeError, "position"):
            session.capture()

        session, _, clock = make_session()
        session.on_lowcmd(valid_command(clock(), dq=np.ones(31)))
        session.on_lowstate(valid_state(clock()))
        with self.assertRaisesRegex(RuntimeError, "dq/tau"):
            session.capture()

    def test_monitor_only_never_activates(self) -> None:
        session, _, _ = ready_session(enable_lowcmd=False)
        self.assertIn("lowcmd_disabled", session.status().blockers)
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            session.activate()

    def test_activation_keeps_capture_for_stream_echo_and_external_writer_guard(self) -> None:
        session, transport, _ = ready_session()

        session.activate()

        self.assertEqual(
            transport.events[-1:], ["start_stream"]
        )
        self.assertNotIn("stop_capture", transport.events)
        self.assertEqual(session.status().state, ControlState.ACTIVE)
        self.assertEqual(transport.command_timeout_s, 0.25)
        np.testing.assert_array_equal(transport.frames[0].q, np.zeros(31))

    def test_source_command_during_handover_faults_and_requires_new_session(self) -> None:
        session, transport, clock = ready_session()
        transport.during_start = lambda: session.on_lowcmd(
            valid_command(clock(), q=np.full(31, 0.01))
        )

        with self.assertRaisesRegex(RuntimeError, "during handover"):
            session.activate()

        self.assertEqual(session.status().state, ControlState.FAULT_LOCKED)
        self.assertIn(
            session.status().fault_reason,
            ("handover_source_detected", "activation_failed"),
        )
        with self.assertRaisesRegex(RuntimeError, "new session"):
            session.reset_fault()

    def test_successful_ik_changes_only_arms_and_failed_ik_is_ignored(self) -> None:
        session, transport, clock = active_session()
        command_count = len(transport.frames)
        session.submit_ik(ik_result(np.ones(31), success=False))
        self.assertEqual(len(transport.frames), command_count)
        self.assertEqual(session.status().state, ControlState.ACTIVE)

        clock.advance(0.10)
        session.on_lowstate(valid_state(clock()))
        session.submit_ik(ik_result(np.ones(31)))

        frame = transport.frames[-1]
        np.testing.assert_array_equal(frame.q[FIXED_SDK_INDICES], np.zeros(17))
        np.testing.assert_allclose(frame.q[ARM_SDK_INDICES], 0.05)
        np.testing.assert_array_equal(
            frame.kp, np.arange(31, dtype=np.float64) + 30.0
        )
        self.assertEqual(transport.smoothing_values[-1], 0.0)

    def test_active_accepts_own_echo_and_faults_on_different_lowcmd(self) -> None:
        session, transport, clock = active_session()
        own = transport.frames[-1]
        session.on_lowcmd(
            LowCmdSnapshot(
                own.q,
                own.dq,
                own.tau,
                own.kp,
                own.kd,
                np.ones(5),
                clock(),
                100,
            )
        )
        self.assertEqual(session.status().state, ControlState.ACTIVE)

        different = own.q.copy()
        different[0] += 0.01
        session.on_lowcmd(valid_command(clock(), q=different))
        self.assertEqual(session.status().state, ControlState.FAULT_LOCKED)
        self.assertEqual(session.status().fault_reason, "unexpected_lowcmd_source")
        command_count = len(transport.frames)
        self.assertFalse(session.submit_ik(ik_result(np.ones(31))))
        self.assertEqual(len(transport.frames), command_count)

    def test_external_lowcmd_replaces_resettable_fault_with_ownership_fault(self) -> None:
        session, transport, clock = active_session()
        own = transport.frames[-1]
        session.on_lowcmd(
            LowCmdSnapshot(
                own.q,
                own.dq,
                own.tau,
                own.kp,
                own.kd,
                np.ones(5),
                clock(),
                102,
            )
        )
        clock.advance(0.11)
        session.poll()
        self.assertEqual(session.status().fault_reason, "lowstate_timeout")

        different = own.q.copy()
        different[0] += 0.01
        session.on_lowcmd(valid_command(clock(), q=different))

        self.assertEqual(session.status().fault_reason, "unexpected_lowcmd_source")
        with self.assertRaisesRegex(RuntimeError, "new session"):
            session.reset_fault()

    def test_missing_stream_echo_fault_locks_and_is_not_resettable(self) -> None:
        session, _, clock = active_session()
        clock.advance(0.11)
        session.on_lowstate(valid_state(clock()))

        session.poll()

        self.assertEqual(session.status().fault_reason, "stream_echo_timeout")
        with self.assertRaisesRegex(RuntimeError, "new session"):
            session.reset_fault()

    def test_freeze_arms_republishes_last_conditioned_frame(self) -> None:
        session, transport, clock = active_session()
        clock.advance(0.10)
        session.on_lowstate(valid_state(clock()))
        session.submit_ik(ik_result(np.ones(31)))
        previous = transport.frames[-1]

        session.freeze_arms()

        np.testing.assert_array_equal(transport.frames[-1].q, previous.q)

    def test_active_poll_refreshes_native_command_timeout_heartbeat(self) -> None:
        session, transport, clock = active_session()
        initial = transport.frames[-1]
        update_count = transport.events.count("update_stream")
        clock.advance(0.03)
        session.on_lowstate(valid_state(clock()))

        session.poll()

        self.assertEqual(
            transport.events.count("update_stream"), update_count + 1
        )
        np.testing.assert_array_equal(transport.frames[-1].q, initial.q)
        self.assertEqual(
            transport.smoothing_values[-1],
            session.config.smoothing_seconds,
        )

    def test_heartbeat_cannot_overwrite_a_newer_concurrent_ik_target(self) -> None:
        session, transport, clock = active_session()
        clock.advance(0.05)
        session.on_lowstate(valid_state(clock()))
        transport.block_next_update = True
        heartbeat = threading.Thread(target=session.poll)
        heartbeat.start()
        self.assertTrue(transport.update_entered.wait(timeout=1.0))

        clock.advance(0.05)
        submitted: list[bool] = []
        ik_thread = threading.Thread(
            target=lambda: submitted.append(session.submit_ik(ik_result(np.ones(31))))
        )
        ik_thread.start()
        transport.release_update.set()
        heartbeat.join(timeout=1.0)
        ik_thread.join(timeout=1.0)

        self.assertFalse(heartbeat.is_alive())
        self.assertFalse(ik_thread.is_alive())
        self.assertEqual(submitted, [True])
        np.testing.assert_allclose(transport.frames[-1].q[ARM_SDK_INDICES], 0.025)

    def test_native_update_exception_fault_locks_session(self) -> None:
        session, transport, clock = active_session()
        clock.advance(0.05)
        session.on_lowstate(valid_state(clock()))
        transport.update_error = RuntimeError("native write failed")

        with self.assertRaisesRegex(RuntimeError, "native write failed"):
            session.submit_ik(ik_result(np.ones(31)))

        self.assertEqual(session.status().state, ControlState.FAULT_LOCKED)
        self.assertEqual(session.status().fault_reason, "stream_update_failed")

    def test_lowstate_timeout_fault_locks_and_requires_fresh_state_to_reset(self) -> None:
        session, transport, clock = active_session()
        clock.advance(0.11)
        session.poll()
        self.assertEqual(session.status().state, ControlState.FAULT_LOCKED)
        self.assertEqual(session.status().fault_reason, "lowstate_timeout")
        with self.assertRaisesRegex(RuntimeError, "fresh LowState"):
            session.reset_fault()

        session.on_lowstate(valid_state(clock()))
        own = transport.frames[-1]
        session.on_lowcmd(
            LowCmdSnapshot(
                own.q,
                own.dq,
                own.tau,
                own.kp,
                own.kd,
                np.ones(5),
                clock(),
                101,
            )
        )
        session.reset_fault()
        self.assertEqual(session.status().state, ControlState.ACTIVE)

    def test_deadline_miss_delta_fault_locks(self) -> None:
        session, transport, _ = active_session()
        transport.deadline_misses = 10
        session.poll()
        self.assertEqual(session.status().state, ControlState.ACTIVE)
        transport.deadline_misses = 11
        session.poll()
        self.assertEqual(session.status().fault_reason, "stream_deadline_misses")

    def test_deadline_misses_expire_from_recent_window_before_faulting(self) -> None:
        session, transport, clock = active_session()
        own = transport.frames[-1]

        transport.deadline_misses = 6
        session.on_lowcmd(
            LowCmdSnapshot(
                own.q, own.dq, own.tau, own.kp, own.kd, np.ones(5), clock(), 100
            )
        )
        session.poll()
        self.assertEqual(session.status().recent_deadline_miss_count, 6)

        clock.advance(1.01)
        session.on_lowstate(valid_state(clock()))
        session.on_lowcmd(
            LowCmdSnapshot(
                own.q, own.dq, own.tau, own.kp, own.kd, np.ones(5), clock(), 101
            )
        )
        transport.deadline_misses = 12
        session.poll()

        self.assertEqual(session.status().state, ControlState.ACTIVE)
        self.assertEqual(session.status().recent_deadline_miss_count, 6)

        transport.deadline_misses = 17
        session.poll()
        self.assertEqual(session.status().recent_deadline_miss_count, 11)
        self.assertEqual(session.status().fault_reason, "stream_deadline_misses")

        session.reset_fault()
        self.assertEqual(session.status().state, ControlState.ACTIVE)
        self.assertEqual(session.status().recent_deadline_miss_count, 0)

    def test_active_tracking_error_faults_fixed_axes_and_arms_separately(self) -> None:
        session, _, clock = active_session()
        fixed_error = np.zeros(31)
        fixed_error[FIXED_SDK_INDICES[0]] = 0.16
        session.on_lowstate(valid_state(clock(), q=fixed_error))
        session.poll()
        self.assertEqual(session.status().fault_reason, "fixed_axis_tracking_error")

        session, _, clock = active_session()
        arm_error = np.zeros(31)
        arm_error[ARM_SDK_INDICES[0]] = 0.36
        session.on_lowstate(valid_state(clock(), q=arm_error))
        session.poll()
        self.assertEqual(session.status().fault_reason, "arm_tracking_error")

    def test_close_is_idempotent_and_exposes_latest_snapshots(self) -> None:
        session, transport, clock = active_session()
        latest = valid_state(clock(), q=np.arange(31))
        session.on_lowstate(latest)
        self.assertIs(session.latest_lowstate(), latest)
        self.assertIsNotNone(session.latest_command_frame())

        session.close()
        session.close()

        self.assertEqual(transport.close_count, 1)
        self.assertEqual(session.status().state, ControlState.CLOSED)


if __name__ == "__main__":
    unittest.main()
