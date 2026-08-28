from __future__ import annotations

from collections.abc import Callable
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

    def start(self, on_lowcmd, on_lowstate) -> None:
        self.events.append("start")
        self.on_lowcmd = on_lowcmd
        self.on_lowstate = on_lowstate

    def stop_command_capture(self) -> None:
        self.events.append("stop_capture")

    def start_stream(self, frame: CommandFrame, command_timeout_s: float) -> None:
        self.events.append("start_stream")
        self.frames.append(frame)
        self.command_timeout_s = command_timeout_s

    def update_stream(self, frame: CommandFrame, smoothing_seconds: float) -> None:
        if self.update_error is not None:
            raise self.update_error
        self.events.append("update_stream")
        self.frames.append(frame)
        self.smoothing_values.append(smoothing_seconds)

    def stream_counts(self) -> tuple[int, int]:
        return self.publish_count, self.deadline_misses

    def close(self) -> None:
        self.close_count += 1
        self.events.append("close")


def valid_command(now: float, *, modes=None, q=None) -> LowCmdSnapshot:
    zeros = np.zeros(31)
    return LowCmdSnapshot(
        zeros if q is None else q,
        np.arange(31, dtype=np.float64) + 10.0,
        np.arange(31, dtype=np.float64) + 20.0,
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
        config=RobotControlConfig(),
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

    def test_monitor_only_never_activates(self) -> None:
        session, _, _ = ready_session(enable_lowcmd=False)
        self.assertIn("lowcmd_disabled", session.status().blockers)
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            session.activate()

    def test_activation_stops_capture_before_native_stream(self) -> None:
        session, transport, _ = ready_session()

        session.activate()

        self.assertEqual(
            transport.events[-2:], ["stop_capture", "start_stream"]
        )
        self.assertEqual(session.status().state, ControlState.ACTIVE)
        self.assertEqual(transport.command_timeout_s, 0.25)
        np.testing.assert_array_equal(transport.frames[0].q, np.zeros(31))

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
        self.assertEqual(transport.smoothing_values[-1], 0.12)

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
        session, _, clock = active_session()
        clock.advance(0.11)
        session.poll()
        self.assertEqual(session.status().state, ControlState.FAULT_LOCKED)
        self.assertEqual(session.status().fault_reason, "lowstate_timeout")
        with self.assertRaisesRegex(RuntimeError, "fresh LowState"):
            session.reset_fault()

        session.on_lowstate(valid_state(clock()))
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
