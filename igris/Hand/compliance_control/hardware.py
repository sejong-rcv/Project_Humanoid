from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Iterable

from .models import RawMotorState


CONTROL_TABLE = {
    "model_number": (0, 2),
    "firmware_version": (6, 1),
    "id": (7, 1),
    "baud_rate": (8, 1),
    "drive_mode": (10, 1),
    "operating_mode": (11, 1),
    "temperature_limit": (31, 1),
    "max_voltage_limit": (32, 2),
    "min_voltage_limit": (34, 2),
    "pwm_limit": (36, 2),
    "current_limit": (38, 2),
    "velocity_limit": (44, 4),
    "min_position_limit": (52, 4),
    "max_position_limit": (48, 4),
    "shutdown": (63, 1),
    "torque_enable": (64, 1),
    "hardware_error_status": (70, 1),
    "position_d_gain": (80, 2),
    "position_i_gain": (82, 2),
    "position_p_gain": (84, 2),
    "feedforward_2nd_gain": (88, 2),
    "feedforward_1st_gain": (90, 2),
    "bus_watchdog": (98, 1),
    "goal_pwm": (100, 2),
    "goal_current": (102, 2),
    "profile_acceleration": (108, 4),
    "profile_velocity": (112, 4),
    "goal_position": (116, 4),
    "present_pwm": (124, 2),
    "present_current": (126, 2),
    "present_velocity": (128, 4),
    "present_position": (132, 4),
    "present_input_voltage": (144, 2),
    "present_temperature": (146, 1),
}


def _signed(value: int, bits: int) -> int:
    sign_bit = 1 << (bits - 1)
    return value - (1 << bits) if value & sign_bit else value


@dataclass
class DynamixelSDKAdapter:
    """Opt-in SDK adapter for one or more motors on a shared bus.

    Single-motor callers can keep using ``motor_id``. Multi-joint runtimes pass
    ``motor_ids`` and use ``read_states`` / per-motor helpers.
    """

    device: str
    baud_rate: int
    motor_id: int | None = None
    motor_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        try:
            import dynamixel_sdk  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "dynamixel_sdk is not installed; hardware support is optional"
            ) from exc
        ids = list(self.motor_ids)
        if self.motor_id is not None and self.motor_id not in ids:
            ids.insert(0, int(self.motor_id))
        if not ids:
            raise RuntimeError("at least one motor_id is required")
        seen: set[int] = set()
        ordered: list[int] = []
        for motor_id in ids:
            if motor_id in seen:
                continue
            seen.add(motor_id)
            ordered.append(int(motor_id))
        self.motor_ids = ordered
        self.motor_id = ordered[0]

        self.sdk: Any = dynamixel_sdk
        self.port = self.sdk.PortHandler(self.device)
        self.packet = self.sdk.PacketHandler(2.0)
        if not self.port.openPort():
            raise RuntimeError(f"failed to open Dynamixel port {self.device}")
        if not self.port.setBaudRate(self.baud_rate):
            self.port.closePort()
            raise RuntimeError(f"failed to set baud rate {self.baud_rate}")
        # Present PWM(124) through Present Temperature(146) form one contiguous
        # 23-byte block. One GroupSyncRead reduces skew and packet overhead.
        self.state_reader = self.sdk.GroupSyncRead(
            self.port, self.packet, 124, 23
        )
        for motor_id in self.motor_ids:
            if not self.state_reader.addParam(motor_id):
                self.port.closePort()
                raise RuntimeError(
                    f"failed to add motor ID {motor_id} to GroupSyncRead"
                )

    def close(self) -> None:
        self.state_reader.clearParam()
        self.port.closePort()

    def _resolve_motor_id(self, motor_id: int | None) -> int:
        mid = self.motor_id if motor_id is None else int(motor_id)
        if mid not in self.motor_ids:
            raise ValueError(f"motor_id {mid} is not managed by this adapter")
        return mid

    def _read(self, name: str, motor_id: int | None = None) -> int:
        address, size = CONTROL_TABLE[name]
        method = getattr(self.packet, f"read{size}ByteTxRx")
        mid = self._resolve_motor_id(motor_id)
        value, comm, error = method(self.port, mid, address)
        if comm != self.sdk.COMM_SUCCESS or error:
            raise RuntimeError(
                f"Dynamixel read {name} failed on id={mid}: "
                f"comm={comm}, device_error={error}"
            )
        return int(value)

    def inspect(self, motor_id: int | None = None) -> dict[str, int]:
        mid = self._resolve_motor_id(motor_id)
        names = (
            "model_number",
            "firmware_version",
            "id",
            "baud_rate",
            "drive_mode",
            "operating_mode",
            "temperature_limit",
            "min_voltage_limit",
            "max_voltage_limit",
            "pwm_limit",
            "current_limit",
            "velocity_limit",
            "min_position_limit",
            "max_position_limit",
            "shutdown",
            "torque_enable",
            "hardware_error_status",
            "position_d_gain",
            "position_i_gain",
            "position_p_gain",
            "feedforward_2nd_gain",
            "feedforward_1st_gain",
            "bus_watchdog",
            "goal_pwm",
            "goal_current",
            "profile_acceleration",
            "profile_velocity",
            "goal_position",
        )
        result = {name: self._read(name, mid) for name in names}
        result["goal_pwm"] = _signed(result["goal_pwm"], 16)
        result["goal_current"] = _signed(result["goal_current"], 16)
        result["goal_position"] = _signed(result["goal_position"], 32)
        result["bus_watchdog"] = _signed(result["bus_watchdog"], 8)
        return result

    def read_state(self, motor_id: int | None = None) -> RawMotorState:
        states = self.read_states()
        return states[self._resolve_motor_id(motor_id)]

    def read_states(self) -> dict[int, RawMotorState]:
        comm = self.state_reader.txRxPacket()
        if comm != self.sdk.COMM_SUCCESS:
            raise RuntimeError(f"Dynamixel GroupSyncRead failed: comm={comm}")
        fields = (
            "present_pwm",
            "present_current",
            "present_velocity",
            "present_position",
            "present_input_voltage",
            "present_temperature",
        )
        timestamp = time.monotonic()
        states: dict[int, RawMotorState] = {}
        for mid in self.motor_ids:
            for name in fields:
                address, size = CONTROL_TABLE[name]
                if not self.state_reader.isAvailable(mid, address, size):
                    raise RuntimeError(
                        f"GroupSyncRead data unavailable for {name} on id={mid}"
                    )

            def grouped(name: str, motor: int = mid) -> int:
                address, size = CONTROL_TABLE[name]
                return int(self.state_reader.getData(motor, address, size))

            states[mid] = RawMotorState(
                timestamp=timestamp,
                motor_id=mid,
                present_position_raw=_signed(grouped("present_position"), 32),
                present_velocity_raw=_signed(grouped("present_velocity"), 32),
                present_current_raw=_signed(grouped("present_current"), 16),
                present_pwm_raw=_signed(grouped("present_pwm"), 16),
                input_voltage_raw=grouped("present_input_voltage"),
                temperature_raw=grouped("present_temperature"),
            )
        return states

    def write_goal_position(
        self, raw_position: int, motor_id: int | None = None
    ) -> None:
        mid = self._resolve_motor_id(motor_id)
        address, _ = CONTROL_TABLE["goal_position"]
        comm, error = self.packet.write4ByteTxRx(
            self.port, mid, address, raw_position & 0xFFFFFFFF
        )
        if comm != self.sdk.COMM_SUCCESS or error:
            raise RuntimeError(
                f"Dynamixel goal write failed on id={mid}: "
                f"comm={comm}, device_error={error}"
            )

    def _write_unsigned(
        self, name: str, value: int, motor_id: int | None = None
    ) -> None:
        address, size = CONTROL_TABLE[name]
        method = getattr(self.packet, f"write{size}ByteTxRx")
        mask = (1 << (8 * size)) - 1
        mid = self._resolve_motor_id(motor_id)
        comm, error = method(self.port, mid, address, value & mask)
        if comm != self.sdk.COMM_SUCCESS or error:
            raise RuntimeError(
                f"Dynamixel write {name} failed on id={mid}: "
                f"comm={comm}, device_error={error}"
            )

    def prepare_limited_position_test(
        self,
        goal_position_raw: int,
        goal_pwm_raw: int,
        profile_velocity_raw: int,
        profile_acceleration_raw: int,
        motor_id: int | None = None,
    ) -> dict[str, int]:
        """Set RAM-only limits while torque is off and return read-back values."""

        mid = self._resolve_motor_id(motor_id)
        if self._read("torque_enable", mid) != 0:
            raise RuntimeError("limited test preparation requires Torque Enable 0")
        self.write_goal_position(goal_position_raw, mid)
        self._write_unsigned("goal_pwm", goal_pwm_raw, mid)
        self._write_unsigned("profile_velocity", profile_velocity_raw, mid)
        self._write_unsigned(
            "profile_acceleration", profile_acceleration_raw, mid
        )
        return {
            "goal_position": _signed(self._read("goal_position", mid), 32),
            "goal_pwm": _signed(self._read("goal_pwm", mid), 16),
            "profile_velocity": self._read("profile_velocity", mid),
            "profile_acceleration": self._read("profile_acceleration", mid),
            "torque_enable": self._read("torque_enable", mid),
        }

    def set_torque_enabled_for_test(
        self, enabled: bool, motor_id: int | None = None
    ) -> None:
        """Dedicated test-only torque switch; never called by normal control."""

        targets: Iterable[int]
        if motor_id is None:
            targets = self.motor_ids
        else:
            targets = (self._resolve_motor_id(motor_id),)
        for mid in targets:
            self._write_unsigned("torque_enable", 1 if enabled else 0, mid)
            observed = self._read("torque_enable", mid)
            if observed != (1 if enabled else 0):
                raise RuntimeError(
                    f"Torque Enable read-back verification failed on id={mid}"
                )

    def disable_torque_safely(
        self, retries: int = 5, retry_delay_s: float = 0.02
    ) -> None:
        """Recover an interrupted SDK transaction and verify Torque Enable 0.

        A SIGINT can interrupt the Python SDK after it marks the serial port as
        busy but before it releases that flag. Cleanup then receives
        COMM_PORT_BUSY (-1000). Normal operation is single-threaded, so it is
        safe to release the stale flag, flush partial input, and retry.
        """

        if retries < 1:
            raise ValueError("Torque Disable retries must be positive")
        errors: list[str] = []
        for attempt in range(1, retries + 1):
            self.port.is_using = False
            try:
                self.port.clearPort()
            except Exception as exc:
                errors.append(f"attempt {attempt} clear: {exc}")
            try:
                pending = False
                for mid in self.motor_ids:
                    self._write_unsigned("torque_enable", 0, mid)
                    observed = self._read("torque_enable", mid)
                    if observed != 0:
                        pending = True
                        errors.append(
                            f"attempt {attempt} id={mid} read-back: "
                            f"expected 0, got {observed}"
                        )
                if not pending:
                    return
            except Exception as exc:
                errors.append(f"attempt {attempt}: {exc}")
            if attempt < retries:
                time.sleep(retry_delay_s)
        raise RuntimeError(
            "Torque Disable failed after "
            f"{retries} attempts: {'; '.join(errors)}"
        )

    def set_bus_watchdog_for_test(
        self, value: int, motor_id: int | None = None
    ) -> None:
        """Set/clear the RAM Bus Watchdog and verify its raw value."""

        if not 0 <= value <= 127:
            raise ValueError("Bus Watchdog test value must be in [0, 127]")
        targets: Iterable[int]
        if motor_id is None:
            targets = self.motor_ids
        else:
            targets = (self._resolve_motor_id(motor_id),)
        for mid in targets:
            self._write_unsigned("bus_watchdog", value, mid)
            observed = _signed(self._read("bus_watchdog", mid), 8)
            if observed != value:
                raise RuntimeError(
                    f"Bus Watchdog read-back mismatch on id={mid}: "
                    f"expected {value}, got {observed}"
                )

    def set_position_control_mode(self, motor_id: int | None = None) -> None:
        """Persist Operating Mode 3; caller must verify Torque Enable is zero."""

        self.set_operating_mode(3, motor_id)

    def set_operating_mode(
        self, mode: int, motor_id: int | None = None
    ) -> None:
        """Write Operating Mode; caller must verify Torque Enable is zero."""

        if not 0 <= mode <= 16:
            raise ValueError(f"unsupported Operating Mode: {mode}")
        mid = self._resolve_motor_id(motor_id)
        address, _ = CONTROL_TABLE["operating_mode"]
        comm, error = self.packet.write1ByteTxRx(
            self.port, mid, address, int(mode)
        )
        if comm != self.sdk.COMM_SUCCESS or error:
            raise RuntimeError(
                "Dynamixel Operating Mode write failed on "
                f"id={mid}: mode={mode}, comm={comm}, device_error={error}"
            )
        observed = self._read("operating_mode", mid)
        if observed != int(mode):
            raise RuntimeError(
                f"Operating Mode read-back mismatch on id={mid}: "
                f"expected {mode}, got {observed}"
            )

    def write_goal_current(
        self, goal_current_mA: int, motor_id: int | None = None
    ) -> None:
        """Write Goal Current (signed mA units for XC330)."""

        mid = self._resolve_motor_id(motor_id)
        # XC330 Goal Current is int16; encode two's complement for write.
        raw = int(goal_current_mA) & 0xFFFF
        self._write_unsigned("goal_current", raw, mid)

    def write_profile(
        self,
        velocity_raw: int,
        acceleration_raw: int,
        motor_id: int | None = None,
    ) -> None:
        """Write Profile Velocity / Acceleration (unsigned RAM)."""

        mid = self._resolve_motor_id(motor_id)
        self._write_unsigned("profile_velocity", int(velocity_raw), mid)
        self._write_unsigned("profile_acceleration", int(acceleration_raw), mid)
