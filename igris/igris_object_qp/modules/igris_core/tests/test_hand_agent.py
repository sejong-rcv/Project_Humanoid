from __future__ import annotations

import copy
import threading

from igris_core import (
    DEFAULT_HAND_JOINTS,
    HandController,
)
from igris_core.hand.agent import HandAgent, HandWatchdog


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
        return {motor_id: mode for motor_id in selected}

    def current_limit(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("current_limit", value, selected))
        return {motor_id: value for motor_id in selected}

    def goal_current(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("goal_current", value, selected))
        return {motor_id: value for motor_id in selected}

    def goal_position(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("goal_position", value, selected))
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


def test_agent_observes_fault_stops_all_torque_and_recovers_once():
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
    assert ("torque", False, tuple(DEFAULT_HAND_JOINTS.values())) in bus.calls
    assert ("reboot", (1,)) in bus.calls
    assert not any(call[0] == "torque" and call[1] is True for call in bus.calls)

    reboot_count = sum(call[0] == "reboot" for call in bus.calls)
    second = agent.observe_and_recover()
    assert second["action"] == "observe"
    assert sum(call[0] == "reboot" for call in bus.calls) == reboot_count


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
