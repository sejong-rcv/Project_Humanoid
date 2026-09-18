from __future__ import annotations

import copy

import pytest

from igris_core import (
    DEFAULT_HAND_JOINTS,
    DEFAULT_HAND_POSE_DEG,
    HandConfig,
    HandController,
    HandParameterError,
    HandRebootError,
    HandSafetyError,
)
from igris_core.hand_remote import SshHandTransport


class FakeBus:
    def __init__(self):
        self.is_open = False
        self.calls: list[tuple] = []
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
                "present_voltage_V": 11.9,
                "present_temperature_C": 30,
                "hardware_error_status": 0,
                "hardware_error_flags": [],
            }
            for motor_id in DEFAULT_HAND_JOINTS.values()
        }
        self.reboot_result = None
        self.clear_on_reboot = True

    @property
    def state(self):
        return {
            "connected": self.is_open,
            "device": "/dev/fake",
            "baud_rate": 2_000_000,
            "motor_ids": list(self._motors),
            "motors": copy.deepcopy(self._motors),
            "hardware_error_ids": [
                motor_id
                for motor_id, motor in self._motors.items()
                if motor["hardware_error_status"]
            ],
        }

    def connect(self):
        self.calls.append(("connect",))
        self.is_open = True

    def close(self):
        self.calls.append(("close",))
        self.is_open = False

    def torque(self, enabled, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("torque", enabled, selected))
        for motor_id in selected:
            self._motors[motor_id]["torque_enabled"] = enabled
        return {motor_id: enabled for motor_id in selected}

    def operating_mode(self, mode, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("operating_mode", mode, selected))
        for motor_id in selected:
            self._motors[motor_id]["operating_mode"] = mode
        return {motor_id: mode for motor_id in selected}

    def current_limit(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("current_limit", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["current_limit_mA"] = value
        return {motor_id: value for motor_id in selected}

    def goal_current(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("goal_current", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["goal_current_mA"] = value
        return {motor_id: value for motor_id in selected}

    def goal_position(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("goal_position", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["goal_position"] = value[motor_id]
        return {motor_id: self._motors[motor_id]["goal_position"] for motor_id in selected}

    def reboot(self, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("reboot", selected))
        if self.clear_on_reboot:
            for motor_id in selected:
                self._motors[motor_id]["hardware_error_status"] = 0
                self._motors[motor_id]["hardware_error_flags"] = []
        if self.reboot_result is not None:
            return self.reboot_result
        return {
            "requested_ids": list(selected),
            "rebooted_ids": list(selected),
            "remaining_errors": {},
        }


def test_default_semantic_mapping_matches_current_hand():
    config = HandConfig()

    assert config.joints == DEFAULT_HAND_JOINTS
    assert config.target_pose_deg == DEFAULT_HAND_POSE_DEG
    assert config.operating_mode == 5


def test_over_ssh_factory_is_io_free():
    controller = HandController.over_ssh(host="igrisc@192.168.99.17")

    assert isinstance(controller._bus, SshHandTransport)
    assert controller.is_open is False


def test_recover_without_state_errors_is_a_noop():
    bus = FakeBus()
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.recover()

    assert result["action"] == "none"
    assert result["error_ids_before"] == []
    assert result["recovered_ids"] == []
    assert not any(call[0] == "reboot" for call in bus.calls)


def test_recover_selects_state_error_ids_and_reports_flags():
    bus = FakeBus()
    bus._motors[1]["hardware_error_status"] = 0x20
    bus._motors[1]["hardware_error_flags"] = ["overload"]
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.recover()

    assert bus.calls[-1] == ("reboot", (1,))
    assert result["error_ids_before"] == [1]
    assert result["error_details_before"] == {
        1: {"status": 0x20, "flags": ["overload"]}
    }
    assert result["recovered_ids"] == [1]
    assert result["remaining_error_ids"] == []


def test_recover_raises_when_state_error_persists():
    bus = FakeBus()
    bus._motors[1]["hardware_error_status"] = 0x20
    bus.clear_on_reboot = False
    controller = HandController(bus=bus)
    controller.connect()

    with pytest.raises(HandRebootError, match="left hardware errors"):
        controller.recover()


def test_activate_applies_named_pose_and_safe_sequence():
    bus = FakeBus()
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.activate(pose_deg={"right_mcp": 60.0})

    assert result["torque"] == {motor_id: True for motor_id in DEFAULT_HAND_JOINTS.values()}
    assert bus.calls[:6] == [
        ("connect",),
        ("torque", False, tuple(DEFAULT_HAND_JOINTS.values())),
        ("operating_mode", 5, tuple(DEFAULT_HAND_JOINTS.values())),
        ("current_limit", 500, tuple(DEFAULT_HAND_JOINTS.values())),
        ("goal_current", 500, tuple(DEFAULT_HAND_JOINTS.values())),
        ("goal_position", {1: 683}, (1,)),
    ]
    assert bus.calls[6] == ("torque", True, tuple(DEFAULT_HAND_JOINTS.values()))


def test_named_pose_rejects_unknown_joint_and_bad_unit():
    controller = HandController(bus=FakeBus())

    with pytest.raises(HandParameterError, match="unknown joints"):
        controller.set_pose({"right_index": 0.0})
    with pytest.raises(HandParameterError, match="unit"):
        controller.set_pose({"right_mcp": 0.0}, unit="radians")


def test_on_refuses_hardware_errors_and_recover_is_explicit():
    bus = FakeBus()
    bus._motors[1]["hardware_error_status"] = 0x20
    controller = HandController(bus=bus)
    controller.connect()

    with pytest.raises(HandSafetyError, match="hardware errors"):
        controller.on()

    bus.reboot_result = {"requested_ids": [1], "rebooted_ids": [1], "remaining_errors": {}}
    assert controller.recover(ids=[1])["reboot"]["rebooted_ids"] == [1]
    assert bus.calls[-1] == ("reboot", (1,))
