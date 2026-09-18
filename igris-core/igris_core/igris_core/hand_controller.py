"""Application-level hand control built on :mod:`igris_core.hand`.

``DynamixelHand`` is intentionally a raw bus wrapper.  ``HandController`` is
the small semantic layer applications should use: it names the six joints,
accepts degrees for poses, and applies the safe configure/torque sequence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from typing import Any

from .hand import (
    DEFAULT_BAUD_RATE,
    DEFAULT_DEVICE,
    DynamixelHand,
    HandParameterError,
    HandRebootError,
    HandSafetyError,
)


DEFAULT_HAND_JOINTS = {
    "left_mcp": 4,
    "left_thumb_cmc": 5,
    "left_thumb_ip": 6,
    "right_mcp": 1,
    "right_thumb_cmc": 2,
    "right_thumb_ip": 3,
}

DEFAULT_HAND_POSE_DEG = {
    "left_mcp": 136.0,
    "left_thumb_cmc": 270.0,
    "left_thumb_ip": 260.0,
    "right_mcp": 60.0,
    "right_thumb_cmc": 310.0,
    "right_thumb_ip": 140.0,
}


def _validate_joint_map(joints: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(joints, Mapping) or not joints:
        raise HandParameterError("joints must be a non-empty mapping")
    normalized: dict[str, int] = {}
    for name, motor_id in joints.items():
        if not isinstance(name, str) or not name.strip():
            raise HandParameterError("joint names must be non-empty strings")
        if type(motor_id) is not int or not 0 < motor_id <= 253:
            raise HandParameterError(
                f"motor ID for {name!r} must be an integer in [1, 253]"
            )
        if motor_id in normalized.values():
            raise HandParameterError("each motor ID may have only one joint name")
        normalized[name] = motor_id
    return normalized


@dataclass(frozen=True)
class HandConfig:
    """Semantic configuration for one six-joint hand bus."""

    device: str = DEFAULT_DEVICE
    baud_rate: int = DEFAULT_BAUD_RATE
    joints: Mapping[str, int] = field(
        default_factory=lambda: dict(DEFAULT_HAND_JOINTS)
    )
    operating_mode: int = 5
    current_limit_mA: int = 500
    goal_current_mA: int = 500
    counts_per_rev: int = 4096
    target_pose_deg: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_HAND_POSE_DEG)
    )

    def __post_init__(self) -> None:
        joints = _validate_joint_map(self.joints)
        if not isinstance(self.device, str) or not self.device.strip():
            raise HandParameterError("device must be a non-empty string")
        if type(self.baud_rate) is not int or self.baud_rate <= 0:
            raise HandParameterError("baud_rate must be a positive integer")
        if type(self.counts_per_rev) is not int or self.counts_per_rev <= 0:
            raise HandParameterError("counts_per_rev must be a positive integer")
        if not isinstance(self.target_pose_deg, Mapping):
            raise HandParameterError("target_pose_deg must be a mapping")
        unknown = set(self.target_pose_deg) - set(joints)
        if unknown:
            raise HandParameterError(
                f"target pose contains unknown joints: {sorted(unknown)}"
            )
        for name, degrees in self.target_pose_deg.items():
            if type(degrees) not in (int, float) or not math.isfinite(float(degrees)):
                raise HandParameterError(
                    f"target pose value for {name!r} must be finite"
                )
        object.__setattr__(self, "joints", joints)
        object.__setattr__(self, "target_pose_deg", dict(self.target_pose_deg))


class HandController:
    """Semantic V1 controller for the custom hand.

    The controller hides motor IDs and raw position counts from application
    code.  ``activate()`` performs the explicit sequence
    ``Torque OFF -> parameters -> degree pose -> error check -> Torque ON``.
    Recovery never enables torque by itself.
    """

    def __init__(
        self,
        config: HandConfig | None = None,
        *,
        bus: DynamixelHand | Any | None = None,
    ) -> None:
        self.config = HandConfig() if config is None else config
        if not isinstance(self.config, HandConfig):
            raise TypeError("config must be a HandConfig")
        self._bus = (
            bus
            if bus is not None
            else DynamixelHand(
                device=self.config.device,
                baud_rate=self.config.baud_rate,
                motor_ids=tuple(self.config.joints.values()),
            )
        )
        self._joint_to_id = dict(self.config.joints)
        self._id_to_joint = {
            motor_id: name for name, motor_id in self._joint_to_id.items()
        }

    @classmethod
    def over_ssh(
        cls,
        config: HandConfig | None = None,
        **transport_kwargs: Any,
    ) -> "HandController":
        """Build a controller whose bus is the robot-PC SSH transport.

        The import stays local so importing the semantic controller does not
        start SSH or add any I/O side effects.
        """

        from .hand_remote import SshHandTransport

        return cls(config=config, bus=SshHandTransport(**transport_kwargs))

    @property
    def is_open(self) -> bool:
        return bool(self._bus.is_open)

    @property
    def state(self) -> dict[str, Any]:
        return self.read_state()

    def __enter__(self) -> "HandController":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False

    def connect(self) -> None:
        self._bus.connect()

    def close(self) -> None:
        self._bus.close()

    def read_state(self) -> dict[str, Any]:
        raw = self._bus.state
        motors = raw.get("motors", {})
        joints: dict[str, dict[str, Any]] = {}
        for name, motor_id in self._joint_to_id.items():
            if motor_id not in motors:
                raise HandSafetyError(f"state is missing motor ID {motor_id}")
            joints[name] = {"joint": name, **motors[motor_id]}
        return {
            **raw,
            "joints": joints,
            "ready": not bool(raw.get("hardware_error_ids")),
        }

    def status(self) -> dict[str, Any]:
        """Alias for ``read_state()`` for applications using status polling."""

        return self.read_state()

    def error_ids(self, state: Mapping[str, Any] | None = None) -> tuple[int, ...]:
        """Return hardware-error IDs from a supplied or freshly read state."""

        return self._state_error_ids(self.read_state() if state is None else state)

    def _require_torque_off(self) -> None:
        state = self.read_state()
        if state["hardware_error_ids"]:
            raise HandSafetyError(
                "cannot configure the hand while hardware errors remain: "
                f"ids={state['hardware_error_ids']}"
            )
        enabled = [
            name
            for name, joint in state["joints"].items()
            if joint.get("torque_enabled")
        ]
        if enabled:
            raise HandSafetyError(
                f"Torque must be OFF before configuring the hand: joints={enabled}"
            )

    def _validate_ids(self, ids: Iterable[int] | int | None) -> tuple[int, ...]:
        """Normalize a motor selection against this controller's mapping."""

        if ids is None:
            selected = tuple(self._joint_to_id.values())
        elif isinstance(ids, int):
            selected = (ids,)
        else:
            selected = tuple(int(motor_id) for motor_id in ids)
        if not selected:
            raise HandParameterError("at least one motor ID is required")
        if len(set(selected)) != len(selected):
            raise HandParameterError("motor IDs must not contain duplicates")
        unknown = set(selected) - set(self._id_to_joint)
        if unknown:
            raise HandParameterError(
                f"motor IDs are not managed by this hand: {sorted(unknown)}"
            )
        return selected

    @staticmethod
    def _state_error_ids(state: Mapping[str, Any]) -> tuple[int, ...]:
        """Get faulted IDs from a state snapshot, with a motor-map fallback."""

        reported = state.get("hardware_error_ids")
        reported_ids: tuple[int, ...] = ()
        if isinstance(reported, Iterable) and not isinstance(reported, (str, bytes)):
            reported_ids = tuple(dict.fromkeys(int(motor_id) for motor_id in reported))
        motors = state.get("motors", {})
        if not isinstance(motors, Mapping):
            return reported_ids
        motor_ids = tuple(
            int(motor_id)
            for motor_id, motor in motors.items()
            if isinstance(motor, Mapping) and motor.get("hardware_error_status", 0)
        )
        return tuple(dict.fromkeys((*reported_ids, *motor_ids)))

    @staticmethod
    def _state_error_details(
        state: Mapping[str, Any],
        error_ids: Iterable[int],
    ) -> dict[int, dict[str, Any]]:
        motors = state.get("motors", {})
        if not isinstance(motors, Mapping):
            return {}
        details: dict[int, dict[str, Any]] = {}
        for motor_id in error_ids:
            motor = motors.get(motor_id, motors.get(str(motor_id)))
            if not isinstance(motor, Mapping):
                continue
            flags = motor.get("hardware_error_flags", [])
            details[int(motor_id)] = {
                "status": int(motor.get("hardware_error_status", 0)),
                "flags": (
                    list(flags)
                    if isinstance(flags, Iterable)
                    and not isinstance(flags, (str, bytes))
                    else []
                ),
            }
        return details

    def off(self, ids: Iterable[int] | int | None = None) -> dict[int, bool]:
        selected = self._validate_ids(ids)
        return self._bus.torque(False, ids=selected)

    def on(self, ids: Iterable[int] | int | None = None) -> dict[int, bool]:
        selected = self._validate_ids(ids)
        state = self.read_state()
        error_ids = set(state["hardware_error_ids"]) & set(selected)
        if error_ids:
            raise HandSafetyError(
                "cannot enable torque while hardware errors remain: "
                f"ids={sorted(error_ids)}"
            )
        return self._bus.torque(True, ids=selected)

    def configure(
        self,
        *,
        operating_mode: int | None = None,
        current_limit_mA: int | None = None,
        goal_current_mA: int | None = None,
    ) -> dict[str, Any]:
        """Apply checked parameters while Torque is OFF."""

        self._require_torque_off()
        if operating_mode is not None:
            self._bus.operating_mode(operating_mode)
        if current_limit_mA is not None:
            self._bus.current_limit(current_limit_mA)
        if goal_current_mA is not None:
            self._bus.goal_current(goal_current_mA)
        return self.read_state()

    def set_pose(
        self,
        pose_deg: Mapping[str, float],
        *,
        unit: str = "deg",
    ) -> dict[str, int]:
        """Set named joint goals and return the raw counts that were written."""

        if not isinstance(pose_deg, Mapping) or not pose_deg:
            raise HandParameterError("pose must be a non-empty joint mapping")
        unknown = set(pose_deg) - set(self._joint_to_id)
        if unknown:
            raise HandParameterError(f"pose contains unknown joints: {sorted(unknown)}")
        if unit not in {"deg", "raw"}:
            raise HandParameterError("pose unit must be 'deg' or 'raw'")
        raw_targets: dict[int, int] = {}
        named_targets: dict[str, int] = {}
        for name, value in pose_deg.items():
            if unit == "deg":
                if type(value) not in (int, float) or not math.isfinite(float(value)):
                    raise HandParameterError(
                        f"pose value for {name!r} must be finite degrees"
                    )
                raw = int(round(float(value) * self.config.counts_per_rev / 360.0))
            else:
                if type(value) is not int:
                    raise HandParameterError(
                        f"raw pose value for {name!r} must be an integer"
                    )
                raw = value
            motor_id = self._joint_to_id[name]
            raw_targets[motor_id] = raw
            named_targets[name] = raw
        self._bus.goal_position(raw_targets, ids=tuple(raw_targets))
        return named_targets

    def activate(
        self,
        pose_deg: Mapping[str, float] | None = None,
        *,
        operating_mode: int | None = None,
        current_limit_mA: int | None = None,
        goal_current_mA: int | None = None,
    ) -> dict[str, Any]:
        """Configure the hand and enable torque after a fresh error check."""

        self.off()
        self.configure(
            operating_mode=(
                self.config.operating_mode
                if operating_mode is None
                else operating_mode
            ),
            current_limit_mA=(
                self.config.current_limit_mA
                if current_limit_mA is None
                else current_limit_mA
            ),
            goal_current_mA=(
                self.config.goal_current_mA
                if goal_current_mA is None
                else goal_current_mA
            ),
        )
        self.set_pose(
            self.config.target_pose_deg if pose_deg is None else pose_deg
        )
        torque = self.on()
        return {"state": self.read_state(), "torque": torque}

    def recover(self, ids: Iterable[int] | int | None = None) -> dict[str, Any]:
        """Recover IDs selected from a fresh state snapshot.

        With no explicit IDs only motors that currently report a hardware
        error are rebooted.  An explicit selection remains a deliberate
        override, but the returned report still includes the state errors
        observed before and after the operation.  Recovery never enables
        torque.
        """

        before = self.read_state()
        error_ids_before = self._state_error_ids(before)
        error_details_before = self._state_error_details(before, error_ids_before)
        selected = (
            self._validate_ids(ids)
            if ids is not None
            else error_ids_before
        )
        if not selected:
            return {
                "action": "none",
                "reboot": {
                    "requested_ids": [],
                    "rebooted_ids": [],
                    "remaining_errors": {},
                },
                "error_ids_before": [],
                "error_details_before": {},
                "recovered_ids": [],
                "remaining_error_ids": list(error_ids_before),
                "state": before,
            }

        try:
            result = self._bus.reboot(ids=selected)
        except HandRebootError as exc:
            # Preserve the typed reboot failure while adding the freshest
            # state evidence when the bus can still be read.
            try:
                failed_state = self.read_state()
            except Exception as state_exc:
                raise exc from state_exc
            remaining = self._state_error_ids(failed_state)
            raise HandRebootError(
                f"hand recovery failed for ids={list(selected)}; "
                f"remaining_error_ids={list(remaining)}: {exc}"
            ) from exc

        after = self.read_state()
        remaining_error_ids = self._state_error_ids(after)
        selected_remaining = sorted(set(selected) & set(remaining_error_ids))
        if selected_remaining:
            raise HandRebootError(
                "hand recovery left hardware errors on selected IDs: "
                f"ids={selected_remaining}"
            )
        recovered_ids = [
            motor_id
            for motor_id in selected
            if motor_id in error_ids_before and motor_id not in remaining_error_ids
        ]
        return {
            "action": "reboot",
            "reboot": result,
            "error_ids_before": list(error_ids_before),
            "error_details_before": error_details_before,
            "recovered_ids": recovered_ids,
            "remaining_error_ids": list(remaining_error_ids),
            "state": after,
        }


__all__ = [
    "DEFAULT_HAND_JOINTS",
    "DEFAULT_HAND_POSE_DEG",
    "HandConfig",
    "HandController",
]
