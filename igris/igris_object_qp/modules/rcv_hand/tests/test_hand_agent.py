from __future__ import annotations

import copy
import json
import threading
from datetime import datetime

from rcv_hand import (
    DEFAULT_HAND_JOINTS,
    HandConfig,
    HandController,
)
from rcv_hand.agent import HandAgent, HandWatchdog


class FakeBus:
    def __init__(self):
        self.is_open = False
        self.calls: list[tuple] = []
        self.clear_on_reboot = True
        self.fail_torque_off_once = False
        self.state_reads = 0
        self.second_state_read = threading.Event()
        self._motors = {
            motor_id: {
                "id": motor_id,
                "torque_enabled": False,
                "operating_mode": 5,
                "current_limit_mA": 910,
                "position_p_gain": 1100,
                "goal_current_mA": 0,
                "goal_position": 0,
                "present_current_mA": 0,
                "present_position": 0,
                "present_voltage_V": 12.0,
                "present_temperature_C": 30,
                "hardware_error_status": 0,
                "hardware_error_flags": [],
            }
            for motor_id in DEFAULT_HAND_JOINTS.values()
        }

    @property
    def state(self):
        self.state_reads += 1
        if self.state_reads >= 2:
            self.second_state_read.set()
        return {
            "connected": self.is_open,
            "device": "/dev/fake",
            "baud_rate": 2_000_000,
            "motor_ids": list(self._motors),
            "motors": copy.deepcopy(self._motors),
            "hardware_error_ids": [],
        }

    def connect(self):
        self.calls.append(("connect",))
        self.is_open = True

    def close(self):
        self.calls.append(("close",))
        self.is_open = False

    def torque(self, enabled, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("torque", enabled, selected))
        if not enabled and self.fail_torque_off_once:
            self.fail_torque_off_once = False
            raise RuntimeError("temporary torque-off failure")
        for motor_id in selected:
            self._motors[motor_id]["torque_enabled"] = enabled
        return {motor_id: enabled for motor_id in selected}

    def operating_mode(self, mode, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("operating_mode", mode, selected))
        for motor_id in selected:
            self._motors[motor_id]["operating_mode"] = mode
        return {motor_id: mode for motor_id in selected}

    def current_limit(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("current_limit", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["current_limit_mA"] = value
        return {motor_id: value for motor_id in selected}

    def position_p_gain(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("position_p_gain", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["position_p_gain"] = value
        return {motor_id: value for motor_id in selected}

    def goal_current(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("goal_current", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["goal_current_mA"] = value
        return {motor_id: value for motor_id in selected}

    def goal_position(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("goal_position", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["goal_position"] = value[motor_id]
        return {motor_id: value[motor_id] for motor_id in selected}

    def reboot(self, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("reboot", selected))
        if self.clear_on_reboot:
            for motor_id in selected:
                self._motors[motor_id]["hardware_error_status"] = 0
                self._motors[motor_id]["hardware_error_flags"] = []
        return {
            "requested_ids": list(selected),
            "rebooted_ids": list(selected),
            "remaining_errors": {},
        }


def test_agent_dispatches_named_operations_and_returns_wire_errors():
    bus = FakeBus()
    bus.connect()
    agent = HandAgent(HandController(bus=bus))

    state = agent.handle_request({"id": 1, "method": "state", "params": {}})
    assert state["ok"] is True
    assert state["result"]["joints"]["right_mcp"]["id"] == 1

    off = agent.handle_request({"id": 2, "method": "off", "params": {"ids": [1]}})
    assert off == {"id": 2, "ok": True, "result": {1: False}}

    bad = agent.handle_request({"id": 3, "method": "pose", "params": {}})
    assert bad["ok"] is False
    assert bad["error"]["type"] == "HandParameterError"

    unknown = agent.handle_request({"id": 4, "method": "nope", "params": {}})
    assert unknown["error"]["type"] == "HandParameterError"


def test_agent_dispatches_bus_operations_used_by_ssh_transport():
    bus = FakeBus()
    bus.connect()
    agent = HandAgent(HandController(bus=bus))

    torque = agent.handle_request(
        {"id": 1, "method": "torque", "params": {"enabled": False, "ids": [1]}}
    )
    assert torque == {"id": 1, "ok": True, "result": {1: False}}

    mode = agent.handle_request(
        {"id": 2, "method": "operating_mode", "params": {"mode": 5, "ids": [1]}}
    )
    assert mode == {"id": 2, "ok": True, "result": {1: 5}}

    current = agent.handle_request(
        {
            "id": 3,
            "method": "goal_current",
            "params": {"current_mA": 500, "ids": [1]},
        }
    )
    assert current == {"id": 3, "ok": True, "result": {1: 500}}

    position = agent.handle_request(
        {
            "id": 4,
            "method": "goal_position",
            "params": {"position": {"1": 683}, "ids": [1]},
        }
    )
    assert position == {"id": 4, "ok": True, "result": {1: 683}}

    p_gain = agent.handle_request(
        {
            "id": 5,
            "method": "position_p_gain",
            "params": {"p_gain": 110, "ids": [1]},
        }
    )
    assert p_gain == {"id": 5, "ok": True, "result": {1: 110}}


def test_agent_dispatches_hand_modes_and_default_pose_operations(tmp_path):
    bus = FakeBus()
    for motor in bus._motors.values():
        motor["torque_enabled"] = True
    bus._motors[1]["present_position"] = 683
    controller = HandController(
        config=HandConfig(default_pose_path=tmp_path / "pose.json"),
        bus=bus,
    )
    bus.connect()
    agent = HandAgent(controller)

    compliant = agent.handle_request(
        {
            "id": 1,
            "method": "compliant",
            "params": {"profile": "mcc"},
        }
    )
    assert compliant["ok"] is True
    assert compliant["result"]["mode"] == "mcp_current_limited_hold"

    saved = agent.handle_request({"id": 2, "method": "save_default", "params": {}})
    assert saved["ok"] is True
    assert saved["result"]["pose_raw"]["right_mcp"] == 683

    held = agent.handle_request({"id": 3, "method": "hold", "params": {}})
    assert held["ok"] is True
    assert held["result"]["mode"] == "hold"

    default = agent.handle_request({"id": 4, "method": "default_pose", "params": {}})
    assert default["ok"] is True
    assert default["result"]["pose_deg"]["right_mcp"] > 60.0


def test_agent_observes_fault_stops_only_faulted_torque_and_recovers_once():
    bus = FakeBus()
    bus.connect()
    bus._motors[1]["hardware_error_status"] = 0x20
    bus._motors[1]["hardware_error_flags"] = ["overload"]
    agent = HandAgent(HandController(bus=bus))

    first = agent.observe_and_recover()

    assert first["action"] == "stop_recover"
    assert first["error_ids"] == [1]
    assert first["recovered_ids"] == [1]
    assert first["remaining_error_ids"] == []
    assert ("torque", False, (1,)) in bus.calls
    assert ("reboot", (1,)) in bus.calls
    assert not any(call[0] == "torque" and call[1] is True for call in bus.calls)

    reboot_count = sum(call[0] == "reboot" for call in bus.calls)
    second = agent.observe_and_recover()
    assert second["action"] == "observe"
    assert sum(call[0] == "reboot" for call in bus.calls) == reboot_count



def test_agent_auto_reactivates_saved_pose_only_after_input_voltage_fault():
    bus = FakeBus()
    bus.connect()
    bus._motors[1]["hardware_error_status"] = 0x01
    bus._motors[1]["hardware_error_flags"] = ["input_voltage"]
    agent = HandAgent(HandController(bus=bus))

    recovered = agent.observe_and_recover()

    assert recovered["action"] == "stop_recover_activate"
    assert recovered["recovered_ids"] == [1]
    assert recovered["auto_reactivation"]["eligible"] is True
    assert recovered["auto_reactivation"]["attempted"] is True
    assert recovered["auto_reactivation"]["succeeded"] is True
    assert ("torque", False, (1,)) in bus.calls
    assert ("reboot", (1,)) in bus.calls
    assert ("torque", True, tuple(DEFAULT_HAND_JOINTS.values())) in bus.calls
    assert any(call[0] == "goal_position" for call in bus.calls)


def test_agent_cooldown_prevents_a_second_input_voltage_auto_activation():
    bus = FakeBus()
    bus.connect()
    now = [100.0]
    agent = HandAgent(HandController(bus=bus), monotonic=lambda: now[0])
    bus._motors[1].update(
        hardware_error_status=0x01, hardware_error_flags=["input_voltage"]
    )

    first = agent.observe_and_recover()
    bus._motors[1].update(
        hardware_error_status=0x01, hardware_error_flags=["input_voltage"]
    )
    second = agent.observe_and_recover()

    assert first["action"] == "stop_recover_activate"
    assert second["action"] == "cooldown_latched"
    assert second["auto_reactivation_eligible"] is True
    assert sum(call[0] == "reboot" for call in bus.calls) == 1
    assert sum(call[0] == "goal_position" for call in bus.calls) == 1


def test_agent_latches_persistent_fault_and_keeps_torque_off():
    bus = FakeBus()
    bus.connect()
    bus.clear_on_reboot = False
    bus._motors[1]["hardware_error_status"] = 0x20
    bus._motors[1]["hardware_error_flags"] = ["overload"]
    agent = HandAgent(HandController(bus=bus))

    failed = agent.observe_and_recover()

    assert failed["action"] == "recover_failed"
    assert failed["remaining_error_ids"] == [1]
    assert failed["error"]["type"] == "HandRebootError"
    assert not any(call[0] == "torque" and call[1] is True for call in bus.calls)
    reboot_count = sum(call[0] == "reboot" for call in bus.calls)

    latched = agent.observe_and_recover()
    assert latched["action"] == "latched"
    assert sum(call[0] == "reboot" for call in bus.calls) == reboot_count


def test_agent_retries_stop_after_a_transient_stop_failure():
    bus = FakeBus()
    bus.connect()
    bus.fail_torque_off_once = True
    bus._motors[1]["hardware_error_status"] = 0x20
    agent = HandAgent(HandController(bus=bus))

    failed = agent.observe_and_recover()
    recovered = agent.observe_and_recover()

    assert failed["action"] == "stop_failed"
    assert recovered["action"] == "stop_recover"
    assert ("reboot", (1,)) in bus.calls


def test_watchdog_runs_periodic_state_observation_and_reports_status():
    bus = FakeBus()
    bus.connect()
    agent = HandAgent(HandController(bus=bus))
    watchdog = HandWatchdog(agent, interval_s=0.01)

    watchdog.start()
    try:
        assert bus.second_state_read.wait(timeout=1.0)
        assert bus.state_reads >= 2
        status = agent.handle_request({"id": 1, "method": "state", "params": {}})
        assert status["ok"] is True
        assert status["result"]["watchdog"]["enabled"] is True
        assert status["result"]["watchdog"]["last"]["action"] == "observe"
    finally:
        watchdog.stop()

    assert not watchdog.is_running


def test_watchdog_retains_pre_recovery_fault_and_logs_without_rpc_stdout(capsys):
    bus = FakeBus()
    bus.connect()
    bus._motors[1].update(hardware_error_status=0x20,
                          hardware_error_flags=["overload"],
                          present_current_mA=499, torque_enabled=True)
    agent = HandAgent(HandController(bus=bus))
    HandWatchdog(agent)
    assert agent.observe_and_recover()["action"] == "stop_recover"
    assert agent.observe_and_recover()["action"] == "observe"
    state = agent.dispatch({"method": "state"})
    fault = state["watchdog"]["last_fault"]
    assert state["watchdog"]["last"]["action"] == "observe"
    assert state["hardware_error_ids"] == []
    assert fault["sequence"] == 1
    assert fault["error_ids"] == [1]
    assert datetime.fromisoformat(fault["timestamp_utc"]).utcoffset().total_seconds() == 0
    assert fault["monotonic_ns"] > 0
    motor = fault["joints"]["right_mcp"]
    assert motor["hardware_error_status"] == 0x20
    assert motor["hardware_error_flags"] == ["overload"]
    assert motor["present_current_mA"] == 499
    assert motor["torque_enabled"] is True
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err) == fault
    motor["hardware_error_status"] = 0
    assert agent.watchdog_last_fault()["joints"]["right_mcp"]["hardware_error_status"] == 0x20
    assert not any(c[0] == "torque" and c[1] is True for c in bus.calls)


def test_watchdog_retains_each_new_fault_in_journal_not_every_latched_poll(capsys):
    bus = FakeBus()
    bus.connect()
    bus.clear_on_reboot = False
    bus._motors[1]["hardware_error_status"] = 0x20
    agent = HandAgent(HandController(bus=bus))
    agent.observe_and_recover()
    agent.observe_and_recover()
    assert agent.watchdog_last_fault()["sequence"] == 1
    bus._motors[1]["hardware_error_status"] = 0
    agent.observe_and_recover()
    bus._motors[4]["hardware_error_status"] = 4
    agent.observe_and_recover()
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [e["error_ids"] for e in events] == [[1], [4]]
    assert agent.watchdog_last_fault()["sequence"] == 2


def test_watchdog_stop_failure_also_retains_fault(capsys):
    bus = FakeBus()
    bus.connect()
    bus.fail_torque_off_once = True
    bus._motors[1]["hardware_error_status"] = 0x20
    agent = HandAgent(HandController(bus=bus))
    assert agent.observe_and_recover()["action"] == "stop_failed"
    assert agent.watchdog_last_fault()["error_ids"] == [1]
    assert json.loads(capsys.readouterr().err)["error_ids"] == [1]


def test_watchdog_logging_failure_does_not_prevent_stop_or_recovery(monkeypatch):
    class BrokenStderr:
        def write(self, text):
            raise OSError("journal unavailable")
    bus = FakeBus()
    bus.connect()
    bus._motors[1]["hardware_error_status"] = 0x20
    agent = HandAgent(HandController(bus=bus))
    monkeypatch.setattr("rcv_hand.agent.sys.stderr", BrokenStderr())
    assert agent.observe_and_recover()["action"] == "stop_recover"
    assert ("torque", False, (1,)) in bus.calls
    assert ("reboot", (1,)) in bus.calls
