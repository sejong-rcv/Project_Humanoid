from dataclasses import replace
import math
import threading

import pytest

from tow3_relay.buttons import ControllerEdgeDetector
from tow3_relay.config import RelayMode
from tow3_relay.palm_authority import PalmAuthorityController
from tow3_relay.pyroki_protocol import PalmMode, StateMessage, TargetMessage
from tow3_relay.relay_runtime import RelayRuntime
from tow3_relay.waist import WaistController, WaistMode

from conftest import FakeBridge, FakePyrokiLink


def _runtime(config, mode):
    link = FakePyrokiLink()
    return RelayRuntime(
        config,
        FakeBridge(),
        WaistController((0, 1, 2), blend_seconds=0.8, max_state_age=0.5),
        PalmAuthorityController(config.pyroki, link),
        ControllerEdgeDetector(joystick_deadband=0.15, joystick_max_hz=10.0),
        mode=mode,
    )


def _target(sequence, mode, now, q=0.5, *, source_state_sequence=0,
            source_state_at=None, valid=True):
    return TargetMessage(
        2, sequence, now, mode, source_state_sequence,
        now if source_state_at is None else source_state_at,
        tuple(q + 0.01 * index for index in range(14)),
        0.4, valid, "" if valid else "ik_failed",
    )


def replace_controller(frame, **right_updates):
    left, right = frame["controllerProc"]["sides"]
    return {
        "controllerProc": {
            "sides": [left, {**right, **right_updates}],
        },
    }


def test_lowcmd_callback_transforms_once_then_writes_downstream(runtime, sample_lowcmd):
    runtime.on_lowcmd(sample_lowcmd, now=10.0)
    assert runtime.bridge.downstream_lowcmd_writes == [sample_lowcmd]


def _enter_palm(runtime, command, state):
    runtime.on_downstream_lowstate(state, now=10.0)
    runtime.on_lowcmd(command, now=10.0)
    runtime.mark_low_handoff()
    runtime.palm.activate_facing(10.0)
    runtime.on_pyroki_target(_target(0, PalmMode.PALM_FACING, 10.0), now=10.0)


def _enter_hold(runtime, command, state):
    runtime.on_downstream_lowstate(state, now=10.0)
    runtime.on_lowcmd(command, now=10.0)
    runtime.mark_low_handoff()
    assert runtime.request_facing(10.0)


def test_facing_holds_arms_and_keeps_streaming_before_and_after_ik_failure(
        runtime, sample_lowcmd, fresh_lowstate):
    _enter_hold(runtime, sample_lowcmd, fresh_lowstate)
    runtime.bridge.downstream_lowcmd_writes.clear()
    assert runtime.palm.mode.value == "PALM_HOLD"
    assert runtime.palm.link.sent == []  # solve only after hold blend
    runtime.watchdog_tick(10.0)
    assert runtime.bridge.downstream_lowcmd_writes[-1].motors[15].q == sample_lowcmd.motors[15].q
    for i in range(1, 202):
        now = 10.0 + i / 100
        runtime.on_downstream_lowstate(fresh_lowstate, now=now)
        runtime.watchdog_tick(now)
    request = runtime.palm.link.sent[-1]
    runtime.on_pyroki_target(_target(request.sequence, PalmMode.PALM_FACING, 12.01, valid=False), now=12.01)
    runtime.watchdog_tick(12.02)
    assert not runtime.is_stopped
    assert runtime.palm.mode.value == "PALM_HOLD"
    assert len(runtime.bridge.downstream_lowcmd_writes) == 203
    sent = runtime.bridge.downstream_lowcmd_writes[-1]
    assert sent.motors[15].q == fresh_lowstate.joint_q[15]
    assert sent.motors[15].dq == sent.motors[15].tau == 0.
    assert sent.motors[15].kp == sample_lowcmd.motors[15].kp
    assert len(runtime.palm.link.sent) == 1  # no auto retry or HOLD worker requests


def test_hold_b_requires_fresh_tow3_and_cancels_delayed_ik(
        runtime, sample_lowcmd, fresh_lowstate, released_frame):
    _enter_hold(runtime, sample_lowcmd, fresh_lowstate)
    runtime.on_telemetry(released_frame, now=10.6)
    runtime.on_telemetry(replace_controller(released_frame, sw2=1), now=10.61)
    assert runtime.palm.mode.value == "PALM_HOLD"
    runtime.on_lowcmd(sample_lowcmd, now=10.62)
    runtime.on_telemetry(released_frame, now=10.62)
    runtime.on_telemetry(replace_controller(released_frame, sw2=1), now=10.63)
    assert runtime.palm.mode is PalmMode.RETURN_BLEND
    runtime.on_lowcmd(sample_lowcmd, now=10.9)
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.9)
    runtime.watchdog_tick(10.9)
    assert all(m.mode is PalmMode.TOW3 for m in runtime.palm.link.sent)


def test_hold_success_blends_from_last_output(
        runtime, sample_lowcmd, fresh_lowstate):
    _enter_hold(runtime, sample_lowcmd, fresh_lowstate)
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.81)
    runtime.watchdog_tick(10.81)
    previous = runtime.bridge.downstream_lowcmd_writes[-1]
    request = runtime.palm.link.sent[-1]
    runtime.on_pyroki_target(_target(request.sequence, PalmMode.PALM_FACING, 10.82, q=1.), now=10.82)
    runtime.watchdog_tick(10.82)
    assert runtime.bridge.downstream_lowcmd_writes[-1].motors[15].q == pytest.approx(previous.motors[15].q)
    assert runtime.palm.mode is PalmMode.PALM_FACING


def test_facing_refuses_hold_without_fresh_state(runtime, sample_lowcmd):
    runtime.on_lowcmd(sample_lowcmd, now=10.)
    assert not runtime.request_facing(10.)
    assert runtime.palm.mode is PalmMode.TOW3


def test_hold_stops_output_on_stale_lowstate(runtime, sample_lowcmd, fresh_lowstate):
    _enter_hold(runtime, sample_lowcmd, fresh_lowstate)
    before = len(runtime.bridge.downstream_lowcmd_writes)
    runtime.watchdog_tick(10.6)
    assert runtime.stop_reason == "target LowState stale"
    assert len(runtime.bridge.downstream_lowcmd_writes) == before


def test_hold_survives_worker_timeout_and_tow3_arm_updates(
        runtime, sample_lowcmd, fresh_lowstate):
    _enter_hold(runtime, sample_lowcmd, fresh_lowstate)
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.81)
    runtime.watchdog_tick(10.81)
    runtime.palm.link.connected = False
    changed = replace(sample_lowcmd, motors=tuple(replace(m, q=2., kp=500.) for m in sample_lowcmd.motors))
    runtime.on_lowcmd(changed, now=13.0)
    runtime.on_downstream_lowstate(fresh_lowstate, now=13.0)
    runtime.watchdog_tick(13.0)
    assert not runtime.is_stopped
    assert runtime.palm.requested_mode is None
    sent = runtime.bridge.downstream_lowcmd_writes[-1]
    assert sent.motors[15].q == fresh_lowstate.joint_q[15]
    assert sent.motors[15].kp == sample_lowcmd.motors[15].kp
    assert sent.motors[3] == changed.motors[3]


def test_palm_publishes_on_tick_not_on_tow3_callback(runtime, sample_lowcmd, fresh_lowstate):
    _enter_palm(runtime, sample_lowcmd, fresh_lowstate)
    runtime.bridge.downstream_lowcmd_writes.clear()
    live = replace(sample_lowcmd, motors=tuple(replace(m, q=m.q + .1, kp=m.kp + 20) for m in sample_lowcmd.motors))
    runtime.on_lowcmd(live, now=10.1)
    assert runtime.bridge.downstream_lowcmd_writes == []
    runtime.watchdog_tick(10.1)
    sent = runtime.bridge.downstream_lowcmd_writes[-1]
    assert sent.motors[:15] == live.motors[:15]
    assert sent.motors[15].q != live.motors[15].q
    assert sent.motors[15].kp == sample_lowcmd.motors[15].kp
    assert sent.motors[15].tau == 0.0


def test_palm_survives_tow3_loss_with_fresh_worker_and_state(runtime, sample_lowcmd, fresh_lowstate):
    _enter_palm(runtime, sample_lowcmd, fresh_lowstate)
    runtime.watchdog_tick(10.2)  # request held-target refresh
    request = runtime.palm.link.sent[-1]
    assert request.refresh_only
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.6)
    runtime.on_pyroki_target(_target(request.sequence, PalmMode.PALM_FACING, 10.6), now=10.6)
    runtime.watchdog_tick(10.6)
    assert not runtime.is_stopped
    sent = runtime.bridge.downstream_lowcmd_writes[-1]
    assert sent.motors[3].q == sample_lowcmd.motors[3].q
    assert sent.motors[3].dq == sent.motors[3].tau == 0.0
    assert sent.motors[3].kp == sample_lowcmd.motors[3].kp


def test_palm_stops_when_worker_outputs_stall(runtime, sample_lowcmd, fresh_lowstate):
    _enter_palm(runtime, sample_lowcmd, fresh_lowstate)
    runtime.on_lowcmd(sample_lowcmd, now=10.6)
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.6)
    before = len(runtime.bridge.downstream_lowcmd_writes)
    runtime.watchdog_tick(10.6)
    assert runtime.stop_reason == "PyRoki output stale"
    assert len(runtime.bridge.downstream_lowcmd_writes) == before


def test_b_requires_fresh_tow3_command(runtime, sample_lowcmd, fresh_lowstate, released_frame):
    _enter_palm(runtime, sample_lowcmd, fresh_lowstate)
    runtime.on_telemetry(released_frame, now=10.6)
    runtime.on_telemetry(replace_controller(released_frame, sw2=1), now=10.7)
    assert runtime.palm.mode is PalmMode.PALM_FACING
    runtime.on_lowcmd(sample_lowcmd, now=10.8)
    runtime.on_telemetry(released_frame, now=10.8)
    runtime.on_telemetry(replace_controller(released_frame, sw2=1), now=10.9)
    assert runtime.palm.mode is PalmMode.RETURN_BLEND


def test_independent_palm_stream_with_real_unix_worker(
        runtime, sample_lowcmd, fresh_lowstate, tmp_path):
    """No DDS: real socket/worker/runtime, fake IK endpoint and output sink."""
    import time
    from types import SimpleNamespace
    from tow3_relay.pyroki_link import PyrokiLink
    from tow3_relay.pyroki_state import LatestStateMonitor
    from tow3_relay.pyroki_worker import PalmSolverSession, serve

    monitor = LatestStateMonitor()
    solution = SimpleNamespace(q_sdk=[.5] * 31, solved_hands=None, success=True, reasons=())
    session = PalmSolverSession(monitor, None, None, None,
        minimum_gap_m=.1, state_timeout_s=.5,
        solve_facing=lambda *_, **kw: solution, solve_approach=lambda *_, **kw: solution,
        solve_twist=lambda *_, **kw: solution, palm_gap=lambda _: .4)
    socket_path = tmp_path / "independent.sock"
    ready = tmp_path / "ready"
    stop = threading.Event()
    worker = threading.Thread(target=serve, args=(socket_path, session, monitor, stop, ready), daemon=True)
    link = PyrokiLink(socket_path, retry_seconds=.01, socket_timeout=.05)
    runtime.palm.link = link
    worker.start()
    try:
        link.start(runtime.on_pyroki_target)
        deadline = time.monotonic() + 2.
        while not link.connected and time.monotonic() < deadline:
            time.sleep(.01)
        assert link.connected
        runtime.on_downstream_lowstate(fresh_lowstate)
        runtime.on_lowcmd(sample_lowcmd)
        runtime.mark_low_handoff()
        assert runtime.palm.activate_facing(time.monotonic())
        while not runtime.palm.owns_arms and time.monotonic() < deadline:
            time.sleep(.01)
        assert runtime.palm.owns_arms
        # Deliberately send NO further TOW3 LowCmd for longer than its timeout.
        end = time.monotonic() + 1.2
        while time.monotonic() < end:
            runtime.on_downstream_lowstate(fresh_lowstate)
            runtime.watchdog_tick()
            time.sleep(.01)
        assert not runtime.is_stopped
        assert len(runtime.bridge.downstream_lowcmd_writes) > 40
        assert runtime.bridge.downstream_lowcmd_writes[-1].motors[15].q == pytest.approx(.5)
        assert runtime.bridge.downstream_lowcmd_writes[-1].motors[3].dq == 0.
    finally:
        link.close()
        stop.set()
        worker.join(timeout=2.)
    assert not worker.is_alive()


def test_hold_stream_during_slow_failed_ik_over_real_socket(
        runtime, sample_lowcmd, fresh_lowstate, tmp_path):
    """A 250ms solve must not block the command loop or end local HOLD."""
    import time
    from types import SimpleNamespace
    from tow3_relay.pyroki_link import PyrokiLink
    from tow3_relay.pyroki_state import LatestStateMonitor
    from tow3_relay.pyroki_worker import PalmSolverSession, serve

    solving = threading.Event()
    stamps = []
    during_solve = []
    def slow_failure(*_, **kwargs):
        solving.set()
        time.sleep(.25)
        solving.clear()
        return SimpleNamespace(q_sdk=[0.] * 31, solved_hands=None,
                               success=False, reasons=("orientation_residual",))
    monitor = LatestStateMonitor()
    session = PalmSolverSession(monitor, None, None, None,
        minimum_gap_m=.1, state_timeout_s=.5, solve_facing=slow_failure,
        solve_approach=slow_failure, solve_twist=slow_failure, palm_gap=lambda _: .4)
    path = tmp_path / "slow.sock"
    stop = threading.Event()
    worker = threading.Thread(target=serve, args=(path, session, monitor, stop, tmp_path / "ready"), daemon=True)
    link = PyrokiLink(path, retry_seconds=.01, socket_timeout=.05)
    runtime.palm.link = link
    worker.start()
    try:
        link.start(runtime.on_pyroki_target)
        deadline = time.monotonic() + 2.
        while not link.connected and time.monotonic() < deadline:
            time.sleep(.01)
        assert link.connected
        runtime.on_downstream_lowstate(fresh_lowstate)
        runtime.on_lowcmd(sample_lowcmd)
        runtime.mark_low_handoff()
        assert runtime.request_facing(time.monotonic())
        end = time.monotonic() + 1.7
        while time.monotonic() < end:
            runtime.on_downstream_lowstate(fresh_lowstate)
            before = len(runtime.bridge.downstream_lowcmd_writes)
            runtime.watchdog_tick()
            assert len(runtime.bridge.downstream_lowcmd_writes) == before + 1
            stamps.append(time.monotonic())
            if solving.is_set():
                during_solve.append(stamps[-1])
            time.sleep(.01)
        assert len(during_solve) >= 10
        assert not runtime.is_stopped
        assert runtime.palm.mode is PalmMode.PALM_HOLD
        assert runtime.palm.requested_mode is None
        assert runtime.bridge.downstream_lowcmd_writes[-1].motors[15].q == fresh_lowstate.joint_q[15]
        print(f"HOLD samples={len(stamps)} solve_samples={len(during_solve)} "
              f"max_gap_ms={max(b-a for a,b in zip(stamps, stamps[1:]))*1000:.2f}")
    finally:
        link.close()
        stop.set()
        worker.join(timeout=2.)
    assert not worker.is_alive()


def test_relay_target_state_becomes_authoritative_and_is_written_upstream(runtime, fresh_lowstate):
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.0)
    assert runtime.latest_target_state == fresh_lowstate
    assert runtime.latest_authoritative_state == fresh_lowstate
    assert runtime.bridge.upstream_lowstate_writes == [fresh_lowstate]


def test_target_lowstate_is_forwarded_to_pyroki_with_sequence_imu_and_callback_time(
        runtime, fresh_lowstate):
    second = replace(fresh_lowstate, joint_q=(0.7,) * 31)

    runtime.on_downstream_lowstate(fresh_lowstate, now=10.0)
    runtime.on_downstream_lowstate(second, now=10.1)

    first_message, second_message = runtime.palm.link.states
    assert first_message.sequence == 0
    assert first_message.sent_at == 10.0
    assert first_message.joint_q == fresh_lowstate.joint_q
    assert first_message.imu_wxyz == fresh_lowstate.imu_wxyz
    assert second_message.sequence == 1
    assert second_message.sent_at == 10.1
    assert second_message.joint_q == (0.7,) * 31
    assert second_message.imu_wxyz == fresh_lowstate.imu_wxyz


def test_concurrent_target_lowstate_callbacks_allocate_ordered_unique_sequences(
        runtime, fresh_lowstate, monkeypatch):
    first_constructor_entered = threading.Event()
    second_constructor_entered = threading.Event()
    constructor_lock = threading.Lock()
    constructor_count = 0

    def synchronized_state_message(**kwargs):
        nonlocal constructor_count
        with constructor_lock:
            constructor_count += 1
            call_number = constructor_count
        if call_number == 1:
            first_constructor_entered.set()
            second_constructor_entered.wait(0.2)
        else:
            second_constructor_entered.set()
        return StateMessage(**kwargs)

    monkeypatch.setattr("tow3_relay.relay_runtime.StateMessage", synchronized_state_message)
    second = replace(fresh_lowstate, joint_q=(0.7,) * 31)
    first_callback = threading.Thread(
        target=runtime.on_downstream_lowstate, args=(fresh_lowstate,), kwargs={"now": 10.0},
    )
    second_callback = threading.Thread(
        target=runtime.on_downstream_lowstate, args=(second,), kwargs={"now": 10.1},
    )

    first_callback.start()
    assert first_constructor_entered.wait(1.0)
    second_callback.start()
    first_callback.join(2.0)
    second_callback.join(2.0)

    assert not first_callback.is_alive()
    assert not second_callback.is_alive()
    assert [message.sequence for message in runtime.palm.link.states] == [0, 1]
    assert runtime.palm.latest_state_sequence == 1


def test_target_lowstate_without_imu_is_not_forwarded_to_pyroki(runtime, fresh_lowstate):
    runtime.on_downstream_lowstate(replace(fresh_lowstate, imu_wxyz=None), now=10.0)

    assert runtime.palm.link.states == []
    assert runtime.palm.latest_state_sequence is None


def test_dual_sim_keeps_validation_authoritative_and_never_returns_target_upstream(config, fresh_lowstate):
    runtime = _runtime(config, RelayMode.DUAL_SIM)
    validation = replace(fresh_lowstate, joint_q=(0.4, 0.5, 0.6) + (0.0,) * 28)

    runtime.on_upstream_lowstate(validation, now=9.9)
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.0)

    assert runtime.latest_authoritative_state == validation
    assert runtime.latest_target_state == fresh_lowstate
    assert runtime.last_authoritative_state_at == 9.9
    assert runtime.last_target_state_at == 10.0
    assert runtime.bridge.upstream_lowstate_writes == []


def test_dual_sim_readiness_requires_validation_and_target_states(config, fresh_lowstate):
    runtime = _runtime(config, RelayMode.DUAL_SIM)
    runtime.on_upstream_lowstate(fresh_lowstate, now=10.0)
    assert runtime.wait_ready(0.0) is False
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.0)
    assert runtime.wait_ready(0.0) is True


def test_relay_readiness_requires_only_target_state(runtime, fresh_lowstate):
    assert runtime.wait_ready(0.0) is False
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.0)
    assert runtime.wait_ready(0.0) is True


def test_stale_lowcmd_after_handoff_stops_forwarding_without_claiming_hold(runtime, clock,
                                                                           sample_lowcmd):
    runtime.mark_low_handoff()
    runtime.on_lowcmd(sample_lowcmd, now=clock.now())
    runtime.last_authoritative_state_at = clock.now()
    clock.advance(0.501)
    runtime.watchdog_tick(clock.now())
    assert runtime.stop_reason == "upstream LowCmd stale"
    assert not hasattr(runtime, "safe_hold_requested")
    assert not hasattr(runtime, "safe_hold_callback")
    runtime.on_lowcmd(sample_lowcmd, now=clock.now())
    assert runtime.bridge.downstream_lowcmd_writes == [sample_lowcmd]


def test_relay_stale_target_after_handoff_requests_safe_stop(runtime, clock, sample_lowcmd):
    runtime.mark_low_handoff()
    runtime.on_lowcmd(sample_lowcmd, now=clock.now())
    runtime.last_authoritative_state_at = clock.now()
    clock.advance(0.501)
    runtime.last_lowcmd_at = clock.now()
    runtime.watchdog_tick(clock.now())
    assert runtime.stop_reason == "target LowState stale"


def test_stale_websocket_keeps_lowcmd_relay_active(runtime, clock, sample_lowcmd):
    runtime.mark_low_handoff()
    runtime.on_lowcmd(sample_lowcmd, now=clock.now())
    runtime.last_authoritative_state_at = clock.now()
    runtime.last_websocket_at = clock.now()
    clock.advance(1.001)
    runtime.last_lowcmd_at = clock.now()
    runtime.last_authoritative_state_at = clock.now()

    runtime.watchdog_tick(clock.now())
    runtime.on_lowcmd(sample_lowcmd, now=clock.now())

    assert runtime.stop_reason is None
    assert runtime.bridge.downstream_lowcmd_writes == [sample_lowcmd, sample_lowcmd]


def test_dual_sim_stale_validation_stops_even_when_target_is_fresh(config, clock, sample_lowcmd):
    runtime = _runtime(config, RelayMode.DUAL_SIM)
    runtime.mark_low_handoff()
    runtime.on_lowcmd(sample_lowcmd, now=clock.now())
    runtime.last_authoritative_state_at = clock.now() - 0.501
    runtime.last_target_state_at = clock.now()

    runtime.watchdog_tick(clock.now())

    assert runtime.stop_reason == "validation LowState stale"


def test_right_c_toggles_waist_and_no_longer_holds(
        runtime, sample_lowcmd, fresh_lowstate, released_frame, pressed_frame):
    runtime.on_downstream_lowstate(fresh_lowstate, now=9.9)
    runtime.on_lowcmd(sample_lowcmd, now=9.9)
    runtime.on_telemetry(released_frame, now=10.0)
    runtime.on_telemetry(pressed_frame, now=10.1)
    assert runtime.waist.yaw_target == pytest.approx(math.pi / 2)
    assert runtime.waist.mode is WaistMode.PASS_THROUGH
    runtime.on_telemetry(released_frame, now=10.2)
    assert runtime.waist.mode is WaistMode.PASS_THROUGH


def test_right_b_starts_tow3_return_blend(
        runtime, sample_lowcmd, fresh_lowstate, released_frame):
    runtime.on_downstream_lowstate(fresh_lowstate, now=9.0)
    assert runtime.palm.activate_facing(9.0)
    request = runtime.palm.link.sent[-1]
    runtime.on_pyroki_target(_target(request.sequence, PalmMode.PALM_FACING, 9.0), now=9.0)
    runtime.on_lowcmd(sample_lowcmd, now=10.0)
    runtime.on_telemetry(released_frame, now=10.0)
    right = {**released_frame["controllerProc"]["sides"][1], "sw2": 1}
    pressed = {
        "controllerProc": {
            "sides": [released_frame["controllerProc"]["sides"][0], right],
        },
    }

    runtime.on_telemetry(pressed, now=10.1)
    assert runtime.palm.mode is PalmMode.RETURN_BLEND
    assert runtime.waist.yaw_target is None


def test_cmd_vel_is_suppressed_from_a_request_until_b_returns_authority(
        runtime, sample_lowcmd, fresh_lowstate, released_frame):
    runtime.on_twist("tow3-before")
    runtime.on_downstream_lowstate(fresh_lowstate, now=1.0)
    assert runtime.palm.activate_facing(1.0)
    runtime.on_twist("pending-facing")
    request = runtime.palm.link.sent[-1]
    runtime.on_pyroki_target(
        _target(request.sequence, PalmMode.PALM_FACING, 1.0), now=1.0,
    )
    runtime.on_twist("active-facing")

    runtime.on_lowcmd(sample_lowcmd, now=1.1)
    runtime.on_telemetry(released_frame, now=1.1)
    runtime.on_telemetry(replace_controller(released_frame, sw2=1), now=1.2)
    runtime.on_twist("tow3-after-b")

    assert runtime.bridge.twist_writes == ["tow3-before", "tow3-after-b"]


def test_waist_yaw_uses_target_state_so_reverse_turn_starts_at_actual_angle(
        config, sample_lowcmd, fresh_lowstate, released_frame, pressed_frame):
    runtime = _runtime(config, RelayMode.DUAL_SIM)
    validation = replace(fresh_lowstate, joint_q=(0.4, 0.5, 0.6) + (0.0,) * 28)
    target = replace(fresh_lowstate, joint_q=(1.0, 0.2, 0.3) + (0.0,) * 28)
    runtime.on_upstream_lowstate(validation, now=9.9)
    runtime.on_downstream_lowstate(target, now=9.9)
    runtime.on_lowcmd(sample_lowcmd, now=9.9)

    runtime.on_telemetry(released_frame, now=10.0)
    runtime.on_telemetry(pressed_frame, now=10.1)
    runtime.on_lowcmd(sample_lowcmd, now=10.2)

    assert runtime.bridge.downstream_lowcmd_writes[-1].motors[0].q == pytest.approx(0.998841875)
    assert runtime.bridge.downstream_lowcmd_writes[-1].motors[1:3] == sample_lowcmd.motors[1:3]


def test_right_a_and_joystick_are_consumed_not_dummy(runtime, released_frame, sample_lowcmd, fresh_lowstate):
    runtime.on_downstream_lowstate(fresh_lowstate, now=1.5)
    runtime.on_lowcmd(sample_lowcmd, now=1.5)
    runtime.on_telemetry(released_frame, now=1.0)
    right = {**released_frame["controllerProc"]["sides"][1], "sw3": 1, "x": 0.5}
    frame = {"controllerProc": {"sides": [released_frame["controllerProc"]["sides"][0], right]}}
    runtime.on_telemetry(frame, now=1.2)
    runtime.on_telemetry(frame, now=1.56)
    assert runtime.palm.mode is PalmMode.PALM_HOLD
    assert runtime.palm.joystick_reserved
    assert runtime.dummy_events == []
    assert runtime.stop_reason is None


def test_right_a_double_click_cycles_active_palm_mode(runtime, fresh_lowstate, released_frame, sample_lowcmd):
    _enter_palm(runtime, sample_lowcmd, fresh_lowstate)
    runtime.on_telemetry(released_frame, now=11.0)
    pressed = replace_controller(released_frame, sw3=1)
    runtime.on_telemetry(pressed, now=11.1)
    runtime.on_telemetry(released_frame, now=11.15)
    runtime.on_telemetry(pressed, now=11.3)
    assert runtime.palm.requested_mode is PalmMode.PALM_APPROACH


def test_right_b_remains_available_after_stale_source_target_is_rejected(
        runtime, sample_lowcmd, fresh_lowstate, released_frame):
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.0)
    assert runtime.palm.activate_facing(10.0)
    first = runtime.palm.link.sent[-1]
    runtime.on_pyroki_target(_target(first.sequence, PalmMode.PALM_FACING, 10.0), now=10.0)
    assert runtime.palm.cycle_mode(10.1)
    second = runtime.palm.link.sent[-1]
    runtime.on_pyroki_target(
        _target(
            second.sequence,
            PalmMode.PALM_APPROACH,
            10.1,
            source_state_at=9.59,
        ),
        now=10.1,
    )

    runtime.on_lowcmd(sample_lowcmd, now=10.2)
    runtime.on_telemetry(released_frame, now=10.2)
    runtime.on_telemetry(replace_controller(released_frame, sw2=1), now=10.3)

    assert runtime.palm.mode is PalmMode.RETURN_BLEND


def test_arm_merge_runs_before_independent_waist_yaw(
        runtime, sample_lowcmd, fresh_lowstate):
    runtime.on_downstream_lowstate(fresh_lowstate, now=10.0)
    runtime.palm.activate_facing(10.0)
    request = runtime.palm.link.sent[-1]
    solution = _target(request.sequence, PalmMode.PALM_FACING, 10.0, q=1.0)
    runtime.on_pyroki_target(solution, now=10.0)
    runtime.waist.toggle_yaw(10.0, fresh_lowstate)

    runtime.on_lowcmd(sample_lowcmd, now=11.0)
    runtime.mark_low_handoff()
    runtime.on_downstream_lowstate(fresh_lowstate, now=11.0)
    runtime.palm.tick(10.9)
    refresh = runtime.palm.link.sent[-1]
    runtime.on_pyroki_target(replace(solution, sequence=refresh.sequence,
                                    sent_at=11.0, source_state_at=11.0), now=11.0)
    runtime.watchdog_tick(11.0)

    out = runtime.bridge.downstream_lowcmd_writes[-1]
    assert out.motors[0].q == pytest.approx((fresh_lowstate.joint_q[0] + math.pi / 2) / 2)
    assert [motor.q for motor in out.motors[15:29]] == pytest.approx(solution.arm_q)


def test_activation_uses_exact_robot_and_bridge_paths(runtime):
    runtime.on_telemetry({"other": {"valid": True, "publishState": 2}}, now=1.0)
    assert runtime.robot_valid is False
    assert runtime.publish_state is None
    runtime.on_telemetry({"robot": {"valid": True}, "bridge": {"publishState": 2}}, now=1.1)
    assert runtime.robot_valid is True
    assert runtime.publish_state == 2
