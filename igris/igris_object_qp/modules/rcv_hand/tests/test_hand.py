from __future__ import annotations

import pytest

from rcv_hand import (
    DynamixelHand,
    HandConnectionError,
    HandParameterError,
    HandReadbackError,
    HandRebootError,
    HandSafetyError,
)


IDS = (1, 2, 3, 4, 5, 6)


class FakePort:
    def __init__(self, device: str):
        self.device = device
        self.opened = False
        self.closed = False
        self.baud_rate = None

    def openPort(self):
        self.opened = True
        return True

    def setBaudRate(self, baud_rate: int):
        self.baud_rate = baud_rate
        return True

    def closePort(self):
        self.closed = True


class FakePacket:
    def __init__(self, sdk):
        self.sdk = sdk
        self.rebooted: list[int] = []

    def ping(self, _port, motor_id):
        if motor_id not in self.sdk.registers:
            return 0, -1, 0
        remaining = self.sdk.ping_failures_remaining.get(motor_id, 0)
        if remaining:
            self.sdk.ping_failures_remaining[motor_id] = remaining - 1
            return 0, -3001, 0
        alert = 0x80 if motor_id in self.sdk.alert_ids else 0
        return 1220, 0, alert

    def reboot(self, _port, motor_id):
        self.rebooted.append(motor_id)
        if motor_id not in self.sdk.persistent_error_ids:
            self.sdk.registers[motor_id][70] = 0
        self.sdk.registers[motor_id][64] = 0
        self.sdk.ping_failures_remaining[motor_id] = (
            self.sdk.post_reboot_ping_failures.get(motor_id, 0)
        )
        return 0, 0x80

    def _read(self, motor_id, address, size):
        value = self.sdk.registers[motor_id].get(address, 0)
        if (motor_id, address) in self.sdk.readback_overrides:
            value = self.sdk.readback_overrides[(motor_id, address)]
        alert = 0x80 if motor_id in self.sdk.alert_ids else 0
        return value & ((1 << (size * 8)) - 1), 0, alert

    def _write(self, motor_id, address, value, size):
        self.sdk.registers[motor_id][address] = value & ((1 << (size * 8)) - 1)
        alert = 0x80 if motor_id in self.sdk.alert_ids else 0
        return 0, alert

    def read1ByteTxRx(self, _port, motor_id, address):
        return self._read(motor_id, address, 1)

    def read2ByteTxRx(self, _port, motor_id, address):
        return self._read(motor_id, address, 2)

    def read4ByteTxRx(self, _port, motor_id, address):
        return self._read(motor_id, address, 4)

    def write1ByteTxRx(self, _port, motor_id, address, value):
        return self._write(motor_id, address, value, 1)

    def write2ByteTxRx(self, _port, motor_id, address, value):
        return self._write(motor_id, address, value, 2)

    def write4ByteTxRx(self, _port, motor_id, address, value):
        return self._write(motor_id, address, value, 4)


class FakeSdk:
    COMM_SUCCESS = 0
    registers = {}
    persistent_error_ids: set[int] = set()
    alert_ids: set[int] = set()
    readback_overrides: dict[tuple[int, int], int] = {}
    post_reboot_ping_failures: dict[int, int] = {}
    ping_failures_remaining: dict[int, int] = {}
    ports: list[FakePort] = []
    packet = None

    @classmethod
    def reset(cls):
        cls.registers = {
            motor_id: {
                11: 5,
                38: 910,
                84: 1100,
                64: 0,
                70: 0,
                102: 0,
                116: 0,
                126: 0,
                132: 0,
                144: 119,
                146: 31,
            }
            for motor_id in IDS
        }
        cls.persistent_error_ids = set()
        cls.alert_ids = set()
        cls.readback_overrides = {}
        cls.post_reboot_ping_failures = {}
        cls.ping_failures_remaining = {}
        cls.ports = []
        cls.packet = None

    @classmethod
    def PortHandler(cls, device):
        port = FakePort(device)
        cls.ports.append(port)
        return port

    @classmethod
    def PacketHandler(cls, _version):
        cls.packet = FakePacket(cls)
        return cls.packet


@pytest.fixture(autouse=True)
def reset_fake_sdk():
    FakeSdk.reset()


def make_hand(tmp_path, **kwargs):
    options = {"reboot_verify_timeout_s": 0}
    options.update(kwargs)
    return DynamixelHand(
        device="/dev/fake-hand",
        baud_rate=2_000_000,
        motor_ids=IDS,
        sdk=FakeSdk,
        lock_path=str(tmp_path / "hand.lock"),
        reboot_settle_s=0,
        **options,
    )


def test_construction_is_io_free(tmp_path):
    hand = make_hand(tmp_path)

    assert hand.is_open is False
    assert FakeSdk.ports == []


def test_connect_pings_all_and_state_decodes_signed_values(tmp_path):
    FakeSdk.registers[1][70] = 0x20
    FakeSdk.registers[2][126] = 0xFFFE
    FakeSdk.registers[2][132] = 0xFFFFFFFF
    hand = make_hand(tmp_path)

    hand.connect()
    state = hand.state

    assert state["connected"] is True
    assert state["motor_ids"] == list(IDS)
    assert state["motors"][1]["hardware_error_flags"] == ["overload"]
    assert state["motors"][1]["position_p_gain"] == 1100
    assert state["motors"][2]["present_current_mA"] == -2
    assert state["motors"][2]["present_position"] == -1
    assert state["motors"][2]["present_voltage_V"] == 11.9
    assert state["hardware_error_ids"] == [1]
    hand.close()
    assert all(port.closed for port in FakeSdk.ports)


def test_alert_bit_is_accepted_and_hardware_error_status_remains_visible(tmp_path):
    FakeSdk.alert_ids = {1}
    FakeSdk.registers[1][70] = 0x20
    hand = make_hand(tmp_path)

    hand.connect()
    state = hand.state

    assert state["motors"][1]["hardware_error_status"] == 0x20
    assert state["motors"][1]["hardware_error_flags"] == ["overload"]
    assert state["hardware_error_ids"] == [1]
    hand.close()


def test_reboot_recovers_motor_when_alert_bit_is_set(tmp_path):
    FakeSdk.alert_ids = {1}
    FakeSdk.registers[1][70] = 0x20
    hand = make_hand(tmp_path)
    hand.connect()

    result = hand.reboot(ids=1)

    assert result == {"requested_ids": [1], "rebooted_ids": [1], "remaining_errors": {}}
    assert FakeSdk.packet.rebooted == [1]
    assert FakeSdk.registers[1][70] == 0
    assert FakeSdk.registers[1][64] == 0
    hand.close()


def test_reboot_retries_transient_post_reboot_ping_timeouts(tmp_path):
    FakeSdk.alert_ids = {1}
    FakeSdk.registers[1][70] = 0x20
    FakeSdk.post_reboot_ping_failures = {1: 2}
    hand = make_hand(
        tmp_path,
        reboot_verify_timeout_s=0.1,
        reboot_poll_interval_s=0.001,
    )
    hand.connect()

    result = hand.reboot(ids=1)

    assert result["rebooted_ids"] == [1]
    assert FakeSdk.ping_failures_remaining[1] == 0
    assert FakeSdk.registers[1][70] == 0
    assert FakeSdk.registers[1][64] == 0
    hand.close()


def test_torque_readback_and_parameter_torque_guard(tmp_path):
    hand = make_hand(tmp_path)
    hand.connect()

    assert hand.torque(True, ids=1) == {1: True}
    with pytest.raises(HandSafetyError, match="Torque must be OFF"):
        hand.operating_mode(3, ids=1)

    assert hand.torque(False, ids=1) == {1: False}
    assert hand.operating_mode(3, ids=1) == {1: 3}
    assert hand.current_limit(500, ids=1) == {1: 500}
    assert hand.position_p_gain(110, ids=1) == {1: 110}
    with pytest.raises(HandParameterError, match=r"\[-500, 500\]"):
        hand.goal_current(501, ids=1)
    assert hand.goal_current(-200, ids=1) == {1: -200}
    assert hand.goal_position({1: -1234}, ids=1) == {1: -1234}
    hand.close()


def test_write_requires_readback_match(tmp_path):
    FakeSdk.readback_overrides[(1, 64)] = 0
    hand = make_hand(tmp_path)
    hand.connect()

    with pytest.raises(HandReadbackError, match="torque_enable read-back mismatch"):
        hand.torque(True, ids=1)

    FakeSdk.readback_overrides.clear()
    hand.close()


def test_reboot_without_ids_targets_only_hardware_errors_and_keeps_torque_off(tmp_path):
    FakeSdk.registers[1][70] = 0x20
    FakeSdk.registers[2][64] = 1
    hand = make_hand(tmp_path)
    hand.connect()

    result = hand.reboot()

    assert result == {"requested_ids": [1], "rebooted_ids": [1], "remaining_errors": {}}
    assert FakeSdk.packet.rebooted == [1]
    assert FakeSdk.registers[1][64] == 0
    assert FakeSdk.registers[2][64] == 1
    hand.close()


def test_reboot_reports_persistent_hardware_error(tmp_path):
    FakeSdk.registers[1][70] = 0x20
    FakeSdk.persistent_error_ids = {1}
    hand = make_hand(tmp_path)
    hand.connect()

    with pytest.raises(HandRebootError, match="post-reboot verification timed out"):
        hand.reboot(ids=1)

    assert FakeSdk.registers[1][64] == 0
    hand.close()


def test_connect_failure_closes_port_and_rejects_unknown_ids(tmp_path):
    del FakeSdk.registers[6]
    hand = make_hand(tmp_path)

    with pytest.raises(HandConnectionError, match="ping failed"):
        hand.connect()
    assert hand.is_open is False
    assert FakeSdk.ports[0].closed is True

    hand = make_hand(tmp_path)
    with pytest.raises(HandParameterError, match="not managed"):
        hand.torque(False, ids=99)
