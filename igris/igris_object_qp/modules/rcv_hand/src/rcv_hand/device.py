"""Small, explicit Dynamixel hand controller.

The hand is a separate serial bus from the body DDS transport.  This module
keeps the dependency on ``dynamixel_sdk`` lazy and exposes only the handful of
operations needed by the current six-motor hand: state, torque, reboot, and
the basic XC330 control-table values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import fcntl
import hashlib
import importlib
import threading
import time
from typing import Any


# XC330-T288 control-table entries used by V1.  The addresses match the
# installed igris_c_hand DxlBus and the running ~/Hand adapter.
CONTROL_TABLE: dict[str, tuple[int, int]] = {
    "drive_mode": (10, 1),
    "operating_mode": (11, 1),
    "current_limit": (38, 2),
    "position_p_gain": (84, 2),
    "torque_enable": (64, 1),
    "hardware_error_status": (70, 1),
    "goal_current": (102, 2),
    "goal_position": (116, 4),
    "present_current": (126, 2),
    "present_position": (132, 4),
    "present_input_voltage": (144, 2),
    "present_temperature": (146, 1),
}

SUPPORTED_OPERATING_MODES = frozenset({0, 1, 3, 4, 5, 16})
MAX_CURRENT_MA = 910
MAX_POSITION_P_GAIN = 16383
REBOOT_ALERT = 0x80
DEFAULT_DEVICE = "/dev/ttyUSB0"
DEFAULT_BAUD_RATE = 2_000_000
DEFAULT_MOTOR_IDS = (1, 2, 3, 4, 5, 6)
TORQUE_ON_BY_GOAL_UPDATE = 0x08

HARDWARE_ERROR_FLAGS = {
    0x01: "input_voltage",
    0x04: "overheat",
    0x10: "electrical_shock",
    0x20: "overload",
}


class DynamixelHandError(RuntimeError):
    """Base error for hand operations."""


class HandConnectionError(DynamixelHandError):
    """The serial bus could not be opened or a required motor did not ping."""


class HandTransportError(DynamixelHandError):
    """A packet could not be exchanged with a motor."""


class HandDeviceError(DynamixelHandError):
    """A motor returned a device-error byte for a requested operation."""


class HandReadbackError(DynamixelHandError):
    """A write completed but the register did not contain the requested value."""


class HandSafetyError(DynamixelHandError):
    """An operation would violate the V1 torque or ownership checks."""


class HandParameterError(ValueError, DynamixelHandError):
    """A mode, ID, or control-table value is outside the V1 contract."""


class HandRebootError(DynamixelHandError):
    """A reboot did not leave the motor healthy and torque-off."""


def _signed(raw: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return raw - (1 << bits) if raw & sign else raw


def _flags(value: int) -> list[str]:
    names = [name for bit, name in HARDWARE_ERROR_FLAGS.items() if value & bit]
    known = 0
    for bit in HARDWARE_ERROR_FLAGS:
        known |= bit
    unknown = value & ~known
    if unknown:
        names.append(f"unknown_0x{unknown:02x}")
    return names


def _non_alert_error(error: int) -> int:
    """Return the Protocol 2.0 error-number bits, excluding Alert (0x80)."""

    return int(error) & ~REBOOT_ALERT


class DynamixelHand:
    """V1 controller for one shared XC330 Dynamixel bus.

    Construction performs no I/O.  ``connect()`` owns the port until
    ``close()`` and pings every configured ID before returning.  All public
    operations are serialized and every write is followed by a read-back.
    """

    def __init__(
        self,
        device: str = DEFAULT_DEVICE,
        baud_rate: int = DEFAULT_BAUD_RATE,
        motor_ids: Iterable[int] = DEFAULT_MOTOR_IDS,
        *,
        sdk: Any | None = None,
        lock_path: str | None = None,
        # XC330 may take longer than the protocol round-trip to answer after
        # REBOOT; leave enough time for its controller to come back online.
        reboot_settle_s: float = 0.5,
        reboot_verify_timeout_s: float = 2.0,
        reboot_poll_interval_s: float = 0.1,
        sleeper=time.sleep,
    ) -> None:
        if not isinstance(device, str) or not device.strip():
            raise HandParameterError("device must be a non-empty string")
        if type(baud_rate) is not int or baud_rate <= 0:
            raise HandParameterError("baud_rate must be a positive integer")
        ids = tuple(int(motor_id) for motor_id in motor_ids)
        if not ids:
            raise HandParameterError("motor_ids must contain at least one ID")
        if len(set(ids)) != len(ids):
            raise HandParameterError("motor_ids must not contain duplicates")
        if any(motor_id <= 0 or motor_id > 253 for motor_id in ids):
            raise HandParameterError("Dynamixel IDs must be in [1, 253]")
        if type(reboot_settle_s) not in (int, float) or reboot_settle_s < 0:
            raise HandParameterError("reboot_settle_s must be non-negative")
        if (
            type(reboot_verify_timeout_s) not in (int, float)
            or reboot_verify_timeout_s < 0
        ):
            raise HandParameterError("reboot_verify_timeout_s must be non-negative")
        if (
            type(reboot_poll_interval_s) not in (int, float)
            or reboot_poll_interval_s <= 0
        ):
            raise HandParameterError("reboot_poll_interval_s must be positive")

        self.device = device
        self.baud_rate = baud_rate
        self.motor_ids = ids
        self._sdk = sdk
        self._lock_path = lock_path
        self._reboot_settle_s = float(reboot_settle_s)
        self._reboot_verify_timeout_s = float(reboot_verify_timeout_s)
        self._reboot_poll_interval_s = float(reboot_poll_interval_s)
        self._sleeper = sleeper
        self._port: Any | None = None
        self._packet: Any | None = None
        self._lock_file: Any | None = None
        self._lock = threading.RLock()

    @property
    def is_open(self) -> bool:
        return self._port is not None

    @property
    def state(self) -> dict[str, Any]:
        """Read and return a JSON-friendly snapshot of every managed motor."""

        return self.read_state()

    def __enter__(self) -> "DynamixelHand":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False

    def _load_sdk(self) -> Any:
        if self._sdk is None:
            try:
                self._sdk = importlib.import_module("dynamixel_sdk")
            except ImportError as exc:
                raise HandConnectionError(
                    "dynamixel_sdk is required for DynamixelHand hardware access"
                ) from exc
        return self._sdk

    def _default_lock_path(self) -> str:
        key = hashlib.sha256(
            f"{self.device}\0{self.baud_rate}".encode("utf-8")
        ).hexdigest()[:20]
        return f"/tmp/igris-hand-{key}.lock"

    def connect(self) -> None:
        """Open the bus and require a successful ping from every configured ID."""

        with self._lock:
            if self.is_open:
                return
            sdk = self._load_sdk()
            lock_file = open(self._lock_path or self._default_lock_path(), "a+")
            try:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise HandConnectionError(
                        f"Dynamixel hand bus is already owned: {self.device}"
                    ) from exc

                port = sdk.PortHandler(self.device)
                packet = sdk.PacketHandler(2.0)
                if not port.openPort():
                    raise HandConnectionError(
                        f"failed to open Dynamixel port {self.device}"
                    )
                if not port.setBaudRate(self.baud_rate):
                    raise HandConnectionError(
                        f"failed to set Dynamixel baud rate {self.baud_rate}"
                    )
                self._port, self._packet, self._lock_file = port, packet, lock_file
                for motor_id in self.motor_ids:
                    self._ping(motor_id)
            except BaseException:
                self._release_transport(port=locals().get("port"), lock_file=lock_file)
                raise

    def close(self) -> None:
        """Torque-off all managed motors, close the port, and release ownership."""

        with self._lock:
            if not self.is_open:
                return
            safety_error: Exception | None = None
            try:
                try:
                    self._set_torque(self.motor_ids, False)
                except Exception as exc:  # cleanup must still release the port
                    safety_error = exc
            finally:
                self._release_transport()
            if safety_error is not None:
                raise HandSafetyError(
                    f"failed to verify torque OFF during close: {safety_error}"
                ) from safety_error

    def _release_transport(
        self,
        *,
        port: Any | None = None,
        lock_file: Any | None = None,
    ) -> None:
        active_port = self._port if self._port is not None else port
        active_lock = self._lock_file if self._lock_file is not None else lock_file
        self._port = None
        self._packet = None
        self._lock_file = None
        if active_port is not None:
            try:
                active_port.closePort()
            except Exception:
                pass
        if active_lock is not None:
            try:
                fcntl.flock(active_lock, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                active_lock.close()
            except Exception:
                pass

    def _require_open(self) -> None:
        if not self.is_open or self._packet is None:
            raise HandConnectionError("DynamixelHand is not connected")

    def _resolve_ids(self, ids: Iterable[int] | int | None) -> tuple[int, ...]:
        if ids is None:
            selected = self.motor_ids
        elif isinstance(ids, int):
            selected = (ids,)
        else:
            selected = tuple(int(motor_id) for motor_id in ids)
        if not selected:
            raise HandParameterError("at least one motor ID is required")
        if len(set(selected)) != len(selected):
            raise HandParameterError("motor IDs must not contain duplicates")
        unknown = set(selected) - set(self.motor_ids)
        if unknown:
            raise HandParameterError(
                f"motor IDs are not managed by this hand: {sorted(unknown)}"
            )
        return selected

    def _ping(self, motor_id: int) -> None:
        self._require_open()
        model, comm, error = self._packet.ping(self._port, motor_id)
        success = self._sdk.COMM_SUCCESS
        # Protocol 2.0 sets Alert (0x80) on otherwise valid packets while a
        # motor reports a hardware fault.  The actual cause is in register 70;
        # only the lower error-number bits make this ping invalid.
        if comm != success or _non_alert_error(error):
            raise HandConnectionError(
                f"Dynamixel ping failed on id={motor_id}: model={model}, "
                f"comm={comm}, device_error={error}"
            )

    def _read_raw(self, name: str, motor_id: int) -> int:
        self._require_open()
        address, size = CONTROL_TABLE[name]
        method = getattr(self._packet, f"read{size}ByteTxRx")
        try:
            value, comm, error = method(self._port, motor_id, address)
        except Exception as exc:
            raise HandTransportError(
                f"Dynamixel read {name} failed on id={motor_id}: {exc}"
            ) from exc
        if comm != self._sdk.COMM_SUCCESS:
            raise HandTransportError(
                f"Dynamixel read {name} failed on id={motor_id}: comm={comm}"
            )
        # Alert is informational for reads: accepting it lets callers read
        # Hardware Error Status(70) and recover the motor.  Other packet
        # error-number bits still invalidate the operation.
        if _non_alert_error(error):
            raise HandDeviceError(
                f"Dynamixel read {name} returned device_error={error} on id={motor_id}"
            )
        return int(value)

    def _write_raw(self, name: str, motor_id: int, value: int) -> None:
        self._require_open()
        address, size = CONTROL_TABLE[name]
        method = getattr(self._packet, f"write{size}ByteTxRx")
        mask = (1 << (8 * size)) - 1
        try:
            comm, error = method(self._port, motor_id, address, int(value) & mask)
        except Exception as exc:
            raise HandTransportError(
                f"Dynamixel write {name} failed on id={motor_id}: {exc}"
            ) from exc
        if comm != self._sdk.COMM_SUCCESS:
            raise HandTransportError(
                f"Dynamixel write {name} failed on id={motor_id}: comm={comm}"
            )
        if _non_alert_error(error):
            raise HandDeviceError(
                f"Dynamixel write {name} returned device_error={error} on id={motor_id}"
            )

    def _write_and_verify(
        self,
        name: str,
        motor_id: int,
        value: int,
        *,
        bits: int,
        signed: bool,
    ) -> None:
        self._write_raw(name, motor_id, value)
        observed = self._read_raw(name, motor_id)
        if signed:
            observed = _signed(observed, bits)
            expected = _signed(value & ((1 << bits) - 1), bits)
        else:
            expected = value
        if observed != expected:
            raise HandReadbackError(
                f"{name} read-back mismatch on id={motor_id}: "
                f"expected={expected}, observed={observed}"
            )

    def _set_torque(self, ids: Iterable[int], enabled: bool) -> dict[int, bool]:
        result: dict[int, bool] = {}
        for motor_id in ids:
            expected = 1 if enabled else 0
            observed = self._read_raw("torque_enable", motor_id)
            # Shutdown motors may reject a redundant Torque OFF write.  If
            # the requested state is already present, avoid touching the
            # register and still retain the read-back guarantee.
            if observed != expected:
                self._write_and_verify(
                    "torque_enable", motor_id, expected, bits=8, signed=False
                )
                observed = self._read_raw("torque_enable", motor_id)
            result[motor_id] = bool(observed)
        return result

    def torque(
        self,
        enabled: bool,
        ids: Iterable[int] | int | None = None,
    ) -> dict[int, bool]:
        """Enable or disable torque and verify every affected motor."""

        if type(enabled) is not bool:
            raise HandParameterError("enabled must be bool")
        selected = self._resolve_ids(ids)
        with self._lock:
            self._require_open()
            observed = self._set_torque(selected, enabled)
            expected = {motor_id: enabled for motor_id in selected}
            if observed != expected:
                raise HandReadbackError(
                    "torque read-back mismatch: "
                    f"expected={expected}, observed={observed}"
                )
            return observed

    def read_state(self) -> dict[str, Any]:
        with self._lock:
            self._require_open()
            motors: dict[int, dict[str, Any]] = {}
            for motor_id in self.motor_ids:
                hardware_error = self._read_raw("hardware_error_status", motor_id)
                motors[motor_id] = {
                    "id": motor_id,
                    "drive_mode": self._read_raw("drive_mode", motor_id),
                    "torque_enabled": bool(self._read_raw("torque_enable", motor_id)),
                    "operating_mode": self._read_raw("operating_mode", motor_id),
                    "current_limit_mA": self._read_raw("current_limit", motor_id),
                    "position_p_gain": self._read_raw(
                        "position_p_gain", motor_id
                    ),
                    "goal_current_mA": _signed(
                        self._read_raw("goal_current", motor_id), 16
                    ),
                    "goal_position": _signed(
                        self._read_raw("goal_position", motor_id), 32
                    ),
                    "present_current_mA": _signed(
                        self._read_raw("present_current", motor_id), 16
                    ),
                    "present_position": _signed(
                        self._read_raw("present_position", motor_id), 32
                    ),
                    "present_voltage_V": self._read_raw(
                        "present_input_voltage", motor_id
                    )
                    / 10.0,
                    "present_temperature_C": self._read_raw(
                        "present_temperature", motor_id
                    ),
                    "hardware_error_status": hardware_error,
                    "hardware_error_flags": _flags(hardware_error),
                }
            return {
                "connected": True,
                "device": self.device,
                "baud_rate": self.baud_rate,
                "motor_ids": list(self.motor_ids),
                "motors": motors,
                "hardware_error_ids": [
                    motor_id
                    for motor_id, state in motors.items()
                    if state["hardware_error_status"]
                ],
            }

    def _require_torque_off(self, ids: Iterable[int]) -> None:
        enabled = [
            motor_id
            for motor_id in ids
            if self._read_raw("torque_enable", motor_id)
        ]
        if enabled:
            raise HandSafetyError(
                f"Torque must be OFF before changing this parameter: ids={enabled}"
            )

    def operating_mode(
        self, mode: int, ids: Iterable[int] | int | None = None
    ) -> dict[int, int]:
        if type(mode) is not int or mode not in SUPPORTED_OPERATING_MODES:
            raise HandParameterError(
                f"operating mode must be one of {sorted(SUPPORTED_OPERATING_MODES)}"
            )
        selected = self._resolve_ids(ids)
        with self._lock:
            self._require_open()
            self._require_torque_off(selected)
            for motor_id in selected:
                self._write_and_verify(
                    "operating_mode", motor_id, mode, bits=8, signed=False
                )
            return {
                motor_id: self._read_raw("operating_mode", motor_id)
                for motor_id in selected
            }

    def current_limit(
        self, current_mA: int, ids: Iterable[int] | int | None = None
    ) -> dict[int, int]:
        if type(current_mA) is not int or not 0 <= current_mA <= MAX_CURRENT_MA:
            raise HandParameterError(
                f"current_limit must be an integer in [0, {MAX_CURRENT_MA}] mA"
            )
        selected = self._resolve_ids(ids)
        with self._lock:
            self._require_open()
            self._require_torque_off(selected)
            for motor_id in selected:
                self._write_and_verify(
                    "current_limit", motor_id, current_mA, bits=16, signed=False
                )
            return {
                motor_id: self._read_raw("current_limit", motor_id)
                for motor_id in selected
            }

    def position_p_gain(
        self, p_gain: int, ids: Iterable[int] | int | None = None
    ) -> dict[int, int]:
        """Set Position P Gain while Torque is OFF and verify read-back."""

        if type(p_gain) is not int or not 0 <= p_gain <= MAX_POSITION_P_GAIN:
            raise HandParameterError(
                f"position_p_gain must be an integer in [0, {MAX_POSITION_P_GAIN}]"
            )
        selected = self._resolve_ids(ids)
        with self._lock:
            self._require_open()
            self._require_torque_off(selected)
            for motor_id in selected:
                self._write_and_verify(
                    "position_p_gain", motor_id, p_gain, bits=16, signed=False
                )
            return {
                motor_id: self._read_raw("position_p_gain", motor_id)
                for motor_id in selected
            }

    @staticmethod
    def _values(
        value: int | Mapping[int, int],
        selected: tuple[int, ...],
        name: str,
    ) -> dict[int, int]:
        if isinstance(value, Mapping):
            unknown = set(value) - set(selected)
            missing = set(selected) - set(value)
            if unknown or missing:
                raise HandParameterError(
                    f"{name} mapping must contain exactly selected IDs; "
                    f"missing={sorted(missing)}, unknown={sorted(unknown)}"
                )
            return {motor_id: value[motor_id] for motor_id in selected}
        if type(value) is not int:
            raise HandParameterError(f"{name} must be an integer or ID mapping")
        return {motor_id: value for motor_id in selected}

    def goal_current(
        self,
        current_mA: int | Mapping[int, int],
        ids: Iterable[int] | int | None = None,
    ) -> dict[int, int]:
        selected = self._resolve_ids(ids)
        values = self._values(current_mA, selected, "goal_current")
        with self._lock:
            self._require_open()
            for motor_id, value in values.items():
                limit = self._read_raw("current_limit", motor_id)
                if type(value) is not int or not -limit <= value <= limit:
                    raise HandParameterError(
                        f"goal_current on id={motor_id} must be in "
                        f"[-{limit}, {limit}] mA"
                    )
                self._write_and_verify(
                    "goal_current", motor_id, value, bits=16, signed=True
                )
            return {
                motor_id: _signed(self._read_raw("goal_current", motor_id), 16)
                for motor_id in selected
            }

    def goal_position(
        self,
        position: int | Mapping[int, int],
        ids: Iterable[int] | int | None = None,
    ) -> dict[int, int]:
        selected = self._resolve_ids(ids)
        values = self._values(position, selected, "goal_position")
        minimum, maximum = -(1 << 31), (1 << 31) - 1
        with self._lock:
            self._require_open()
            for motor_id, value in values.items():
                if type(value) is not int or not minimum <= value <= maximum:
                    raise HandParameterError(
                        f"goal_position on id={motor_id} must be a signed 32-bit value"
                    )
                self._write_and_verify(
                    "goal_position", motor_id, value, bits=32, signed=True
                )
            return {
                motor_id: _signed(self._read_raw("goal_position", motor_id), 32)
                for motor_id in selected
            }

    def reboot(self, ids: Iterable[int] | int | None = None) -> dict[str, Any]:
        """Reboot selected motors, or only motors reporting hardware errors.

        Reboot never enables torque.  The reboot status alert byte (0x80) is
        accepted when the packet transport itself succeeds.
        """

        with self._lock:
            self._require_open()
            if ids is None:
                selected = tuple(
                    motor_id
                    for motor_id in self.motor_ids
                    if self._read_raw("hardware_error_status", motor_id)
                )
            else:
                selected = self._resolve_ids(ids)
            if not selected:
                return {"requested_ids": [], "rebooted_ids": [], "remaining_errors": {}}

            # A rebooted motor must already be torque-off.  Turning off only
            # selected IDs keeps a healthy, unrelated motor untouched.
            self._set_torque(selected, False)
            failures: dict[int, str] = {}
            rebooted: list[int] = []
            for motor_id in selected:
                reboot_result = self._packet.reboot(self._port, motor_id)
                # Dynamixel SDK releases return (comm, error); accepting a
                # three-item result keeps the adapter compatible with the
                # small test doubles used by older hand scripts.
                if len(reboot_result) == 2:
                    comm, error = reboot_result
                else:
                    _model, comm, error = reboot_result
                if comm != self._sdk.COMM_SUCCESS or error not in (0, REBOOT_ALERT):
                    failures[motor_id] = f"reboot comm={comm}, device_error={error}"
                    continue
                if self._reboot_settle_s:
                    self._sleeper(self._reboot_settle_s)
                failure = self._verify_reboot(motor_id)
                if failure is not None:
                    failures[motor_id] = failure
                    continue
                rebooted.append(motor_id)

            if failures:
                raise HandRebootError(
                    f"hand reboot failed: {failures}; rebooted={rebooted}"
                )
            return {
                "requested_ids": list(selected),
                "rebooted_ids": rebooted,
                "remaining_errors": {},
            }

    def _verify_reboot(self, motor_id: int) -> str | None:
        """Poll until a rebooted motor is reachable, healthy, and torque-off."""

        deadline = time.monotonic() + self._reboot_verify_timeout_s
        attempts = 0
        last_failure = "motor did not answer post-reboot verification"
        while True:
            attempts += 1
            try:
                self._ping(motor_id)
                hardware_error = self._read_raw("hardware_error_status", motor_id)
                torque_enabled = self._read_raw("torque_enable", motor_id)
                if not hardware_error and not torque_enabled:
                    return None
                last_failure = (
                    "post-reboot state is not safe: "
                    f"hardware_error=0x{hardware_error:02x}, "
                    f"torque_enable={torque_enabled}"
                )
            except DynamixelHandError as exc:
                last_failure = str(exc)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return (
                    "post-reboot verification timed out "
                    f"after {attempts} attempt(s): {last_failure}"
                )
            self._sleeper(min(self._reboot_poll_interval_s, remaining))


__all__ = [
    "CONTROL_TABLE",
    "DEFAULT_BAUD_RATE",
    "DEFAULT_DEVICE",
    "DEFAULT_MOTOR_IDS",
    "DynamixelHand",
    "DynamixelHandError",
    "HandConnectionError",
    "HandDeviceError",
    "HandParameterError",
    "HandReadbackError",
    "HandRebootError",
    "HandSafetyError",
    "HandTransportError",
    "HARDWARE_ERROR_FLAGS",
    "MAX_CURRENT_MA",
    "MAX_POSITION_P_GAIN",
    "REBOOT_ALERT",
    "SUPPORTED_OPERATING_MODES",
]
