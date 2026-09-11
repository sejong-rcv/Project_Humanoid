from types import SimpleNamespace
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from tow3_relay.pyroki_protocol import ControlMessage, PalmMode, TargetMessage
from tow3_relay.pyroki_state import LatestState
from tow3_relay.pyroki_worker import PalmSolverSession, serve


class FakeMonitor:
    def __init__(self, state, sequence=12):
        self.state = state
        self.sequence = sequence

    def latest_lowstate(self):
        return self.state

    def latest_state(self):
        if self.state is None:
            return None
        return LatestState(self.state, self.sequence)


def state(received_at=10.0):
    return SimpleNamespace(
        q_joint=np.arange(31, dtype=float),
        imu_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        received_at_s=received_at,
    )


def solution(q, *, success=True, reasons=()):
    return SimpleNamespace(
        q_sdk=np.full(31, q, dtype=float),
        solved_hands=object(),
        success=success,
        reasons=reasons,
    )


def control(sequence, mode, *, gap=0.4, twist=0.0, now=10.0):
    return ControlMessage(2, sequence, now, mode, gap, twist)


def test_facing_captures_fresh_lowstate_and_returns_sdk_arm_slice():
    calls = []
    facing = solution(0.5)
    monitor = FakeMonitor(state())
    session = PalmSolverSession(
        monitor, object(), object(), object(),
        minimum_gap_m=0.1, state_timeout_s=0.5,
        solve_facing=lambda ground, wrist, q, imu, **kwargs: (
            calls.append((ground, wrist, q.copy(), imu.copy(), kwargs)), facing
        )[1],
        solve_approach=lambda *_args, **_kwargs: solution(0.6),
        solve_twist=lambda *_args, **_kwargs: solution(0.7),
        palm_gap=lambda _hands: 0.4,
    )

    result = session.handle(control(0, PalmMode.PALM_FACING), now=10.1)

    assert result.valid
    assert result.source_state_sequence == 12
    assert result.source_state_at == 10.0
    assert result.approach_max_m == pytest.approx(0.4)
    assert result.arm_q == pytest.approx((0.5,) * 14)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][2], monitor.state.q_joint)
    np.testing.assert_array_equal(calls[0][3], monitor.state.imu_wxyz)
    assert calls[0][4] == {"elbow_pitch_rad": None}


def test_refresh_keeps_goal_without_resolving_and_requires_fresh_state():
    from dataclasses import replace
    calls = []
    session = PalmSolverSession(
        FakeMonitor(state()), object(), object(), object(),
        minimum_gap_m=.1, state_timeout_s=.5,
        solve_facing=lambda *_, **kw: (calls.append(1), solution(.5))[1],
        solve_approach=lambda *_, **kw: solution(.6),
        solve_twist=lambda *_, **kw: solution(.7), palm_gap=lambda _: .4)
    initial = session.handle(control(0, PalmMode.PALM_FACING), now=10.)
    refresh = replace(control(1, PalmMode.PALM_FACING), refresh_only=True)
    assert ControlMessage.from_json_line(refresh.to_json_line()) == refresh
    session.monitor.state = state(10.2)
    held = session.handle(refresh, now=10.2)
    assert held.valid and held.arm_q == initial.arm_q
    assert held.sequence == 1 and held.source_state_at == 10.2
    assert calls == [1]
    assert not session.handle(replace(refresh, sequence=2), now=11.).valid


def test_approach_converts_absolute_gap_to_ratio_and_twist_uses_latest_approach():
    facing = solution(0.5)
    approach = solution(0.6)
    twist = solution(0.7)
    approach_calls = []
    twist_calls = []
    monitor = FakeMonitor(state())
    session = PalmSolverSession(
        monitor, object(), object(), object(),
        minimum_gap_m=0.1, state_timeout_s=0.5,
        solve_facing=lambda *_args, **kw: facing,
        solve_approach=lambda ik, base, *, approach_ratio, minimum_gap_m: (
            approach_calls.append((ik, base, approach_ratio, minimum_gap_m)), approach
        )[1],
        solve_twist=lambda ik, base, *, twist_angle_rad: (
            twist_calls.append((ik, base, twist_angle_rad)), twist
        )[1],
        palm_gap=lambda _hands: 0.4,
    )
    session.handle(control(0, PalmMode.PALM_FACING), now=10.1)
    monitor.state = state(received_at=11.0)

    approached = session.handle(
        control(1, PalmMode.PALM_APPROACH, gap=0.25, now=11.0), now=11.1,
    )
    monitor.state = state(received_at=12.0)
    twisted = session.handle(
        control(2, PalmMode.PALM_TWIST, gap=0.25, twist=0.3, now=12.0), now=12.1,
    )

    assert approached.valid and twisted.valid
    assert approached.source_state_sequence == 12
    assert twisted.source_state_sequence == 12
    assert approach_calls[0][2] == pytest.approx(0.5)
    assert approach_calls[0][3] == pytest.approx(0.1)
    assert twist_calls[0][:2] == (session.approach_ik, approach)
    assert twist_calls[0][2] == pytest.approx(np.deg2rad(3.))
    assert twisted.applied_twist_angle_rad == pytest.approx(np.deg2rad(3.))
    assert twisted.arm_q == pytest.approx((0.7,) * 14)


def test_twist_best_effort_backtracks_holds_boundary_and_reverses():
    calls = []
    def solve(_ik, _base, *, twist_angle_rad):
        calls.append(twist_angle_rad)
        ok = abs(twist_angle_rad) <= np.deg2rad(2.)
        return solution(twist_angle_rad, success=ok,
                        reasons=() if ok else ("self_collision",))
    session = PalmSolverSession(
        FakeMonitor(state()), object(), object(), object(),
        minimum_gap_m=.1, state_timeout_s=.5,
        solve_facing=lambda *_, **kw: solution(0),
        solve_approach=lambda *_, **kw: solution(0),
        solve_twist=solve, palm_gap=lambda _: .4)
    session.handle(control(0, PalmMode.PALM_FACING), now=10.)
    session.handle(control(1, PalmMode.PALM_APPROACH), now=10.)
    first = session.handle(control(2, PalmMode.PALM_TWIST, twist=1.), now=10.)
    assert first.valid
    assert first.applied_twist_angle_rad == pytest.approx(np.deg2rad(1.5))
    assert first.limit_reason == "self_collision"
    assert len(calls) == 2
    assert TargetMessage.from_json_line(first.to_json_line()) == first
    for seq in range(3, 15):
        result = session.handle(control(seq, PalmMode.PALM_TWIST, twist=1.), now=10.)
        assert result.valid
        assert result.applied_twist_angle_rad <= np.deg2rad(2.)
        assert result.arm_q[0] == result.applied_twist_angle_rad
    held = result.applied_twist_angle_rad
    reverse = session.handle(control(15, PalmMode.PALM_TWIST, twist=held-.01), now=10.)
    assert reverse.valid and reverse.applied_twist_angle_rad < held


def test_stale_or_missing_imu_facing_is_rejected_without_capture():
    session = PalmSolverSession(
        FakeMonitor(state(received_at=9.0)), object(), object(), object(),
        minimum_gap_m=0.1, state_timeout_s=0.5,
        solve_facing=lambda *_args, **kw: solution(0.5),
        solve_approach=lambda *_args, **_kwargs: solution(0.6),
        solve_twist=lambda *_args, **_kwargs: solution(0.7),
        palm_gap=lambda _hands: 0.4,
    )
    stale = session.handle(control(0, PalmMode.PALM_FACING), now=10.0)
    session.monitor.state = state(received_at=10.0)
    session.monitor.state.imu_wxyz = None
    no_imu = session.handle(control(1, PalmMode.PALM_FACING), now=10.0)

    assert not stale.valid and stale.reason == "lowstate_stale"
    assert not no_imu.valid and no_imu.reason == "imu_unavailable"


def test_failed_solver_is_reported_as_invalid_target():
    session = PalmSolverSession(
        FakeMonitor(state()), object(), object(), object(),
        minimum_gap_m=0.1, state_timeout_s=0.5,
        solve_facing=lambda *_args, **kw: solution(0.5, success=False, reasons=("ik_failed",)),
        solve_approach=lambda *_args, **_kwargs: solution(0.6),
        solve_twist=lambda *_args, **_kwargs: solution(0.7),
        palm_gap=lambda _hands: 0.4,
    )

    result = session.handle(control(0, PalmMode.PALM_FACING), now=10.1)

    assert not result.valid
    assert result.reason == "ik_failed"
    assert result.arm_q == pytest.approx((0.5,) * 14)


def test_solver_runtime_error_is_returned_without_killing_worker():
    session = PalmSolverSession(
        FakeMonitor(state()), object(), object(), object(),
        minimum_gap_m=0.1, state_timeout_s=0.5,
        solve_facing=lambda *_args, **kw: (_ for _ in ()).throw(RuntimeError("jax failed")),
        solve_approach=lambda *_args, **_kwargs: solution(0.6),
        solve_twist=lambda *_args, **_kwargs: solution(0.7),
        palm_gap=lambda _hands: 0.4,
    )

    result = session.handle(control(0, PalmMode.PALM_FACING), now=10.1)

    assert not result.valid
    assert result.reason == "solver_error:RuntimeError"


class FakeLowState:
    def __init__(self, q_joint, received_at_s, *, imu_wxyz, imu_rpy):
        self.q_joint = np.asarray(q_joint, dtype=float)
        self.received_at_s = float(received_at_s)
        self.imu_wxyz = np.asarray(imu_wxyz, dtype=float)
        self.imu_rpy = np.asarray(imu_rpy, dtype=float)


def test_unix_server_updates_state_then_stamps_facing_target(tmp_path):
    socket_path = tmp_path / "pyroki.sock"
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.bind(str(socket_path))
    except PermissionError:
        pytest.skip("AF_UNIX bind is not permitted in this environment")
    finally:
        probe.close()
    socket_path.unlink()
    stop = threading.Event()
    from tow3_relay.pyroki_state import LatestStateMonitor

    monitor = LatestStateMonitor(lowstate_factory=FakeLowState)
    session = PalmSolverSession(
        monitor, object(), object(), object(),
        minimum_gap_m=0.1, state_timeout_s=1.0,
        solve_facing=lambda *_args, **kw: solution(0.5),
        solve_approach=lambda *_args, **_kwargs: solution(0.6),
        solve_twist=lambda *_args, **_kwargs: solution(0.7),
        palm_gap=lambda _hands: 0.4,
    )
    thread = threading.Thread(target=serve, args=(socket_path, session, monitor, stop))
    thread.start()
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(2.0)
    try:
        deadline = time.monotonic() + 2.0
        while True:
            try:
                client.connect(str(socket_path))
                break
            except (ConnectionRefusedError, FileNotFoundError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        sent_at = time.monotonic()
        from tow3_relay.pyroki_protocol import StateMessage
        state_message = StateMessage(
            2, 23, sent_at, tuple(float(index) for index in range(31)),
            (1.0, 0.0, 0.0, 0.0),
        )
        client.sendall(state_message.to_json_line().encode())
        payload = control(4, PalmMode.PALM_FACING, now=sent_at).to_json_line().encode()
        client.sendall(payload[:9])
        time.sleep(0.30)
        client.sendall(payload[9:])
        received = b""
        while b"\n" not in received:
            received += client.recv(4096)
        target = TargetMessage.from_json_line(received.decode())
        assert target.sequence == 4
        assert target.source_state_sequence == 23
        assert target.valid
    finally:
        stop.set()
        client.close()
        thread.join(2.0)
    assert not thread.is_alive()


def test_unix_server_publishes_ready_after_listen_and_removes_marker_on_exit(tmp_path):
    socket_path = tmp_path / "pyroki.sock"
    ready_file = tmp_path / "pyroki.ready"
    ready_file.write_text("stale\n", encoding="utf-8")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.bind(str(socket_path))
    except PermissionError:
        pytest.skip("AF_UNIX bind is not permitted in this environment")
    finally:
        probe.close()
    socket_path.unlink()
    stop = threading.Event()
    from tow3_relay.pyroki_state import LatestStateMonitor

    session = PalmSolverSession(
        LatestStateMonitor(lowstate_factory=FakeLowState), object(), object(), object(),
        minimum_gap_m=0.1, state_timeout_s=1.0,
        solve_facing=lambda *_args, **kw: solution(0.5),
        solve_approach=lambda *_args, **_kwargs: solution(0.6),
        solve_twist=lambda *_args, **_kwargs: solution(0.7),
        palm_gap=lambda _hands: 0.4,
    )
    thread = threading.Thread(
        target=serve, args=(socket_path, session, LatestStateMonitor(), stop, ready_file),
    )
    thread.start()
    try:
        deadline = time.monotonic() + 2.0
        while True:
            try:
                marker = ready_file.read_text(encoding="utf-8")
            except FileNotFoundError:
                marker = None
            if marker == "ready\n":
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("worker readiness marker was not published")
            time.sleep(0.01)

        assert socket_path.is_socket()
    finally:
        stop.set()
        thread.join(2.0)

    assert not thread.is_alive()
    assert not ready_file.exists()
    assert not socket_path.exists()


def test_worker_source_has_no_dds_transport_symbols():
    source = (Path(__file__).parents[1] / "src" / "tow3_relay" / "pyroki_worker.py").read_text()

    for forbidden in (
        "IgrisSdkTransport",
        "ReadOnlyRobotStateMonitor",
        "ChannelFactory",
        "--domain-id",
        "--namespace",
    ):
        assert forbidden not in source
