from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from typing import Any, ClassVar, TypeVar


class ProtocolError(ValueError):
    pass


class PalmMode(str, Enum):
    TOW3 = "TOW3"
    PALM_HOLD = "PALM_HOLD"  # Relay-local; never sent as an IK request.
    PALM_FACING = "PALM_FACING"
    PALM_APPROACH = "PALM_APPROACH"
    PALM_TWIST = "PALM_TWIST"
    RETURN_BLEND = "RETURN_BLEND"


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ProtocolError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProtocolError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ProtocolError(f"{label} must be finite")
    return result


def _envelope(payload: dict[str, Any]) -> tuple[int, int, float]:
    version = payload.get("version")
    if version != 2:
        raise ProtocolError("version must be 2")
    sequence = payload.get("sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ProtocolError("sequence must be a non-negative integer")
    sent_at = _finite(payload.get("sent_at"), "sent_at")
    return version, sequence, sent_at


def _mode_envelope(payload: dict[str, Any]) -> tuple[int, int, float, PalmMode]:
    version, sequence, sent_at = _envelope(payload)
    try:
        mode = PalmMode(payload.get("mode"))
    except (TypeError, ValueError) as exc:
        raise ProtocolError("invalid mode") from exc
    return version, sequence, sent_at, mode


def _kind(payload: dict[str, Any], expected: str) -> None:
    if payload.get("kind") != expected:
        raise ProtocolError(f"kind must be {expected}")


def _payload(line: str) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProtocolError("invalid JSON") from exc
    if not isinstance(value, dict):
        raise ProtocolError("message must be a JSON object")
    return value


MessageT = TypeVar("MessageT", bound="_JsonMessage")


class _JsonMessage:
    kind: ClassVar[str]

    def to_json_line(self) -> str:
        self._validate()
        payload = asdict(self)  # type: ignore[arg-type]
        payload["kind"] = self.kind
        if hasattr(self, "mode"):
            payload["mode"] = self.mode.value  # type: ignore[attr-defined]
        return json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"

    def _validate(self) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class ControlMessage(_JsonMessage):
    kind: ClassVar[str] = "control"
    version: int
    sequence: int
    sent_at: float
    mode: PalmMode
    approach_gap_m: float
    twist_angle_rad: float
    refresh_only: bool = False

    def _validate(self) -> None:
        _mode_envelope(asdict(self))
        if _finite(self.approach_gap_m, "approach_gap_m") < 0.0:
            raise ProtocolError("approach_gap_m must be non-negative")
        _finite(self.twist_angle_rad, "twist_angle_rad")
        if not isinstance(self.refresh_only, bool):
            raise ProtocolError("refresh_only must be boolean")

    @classmethod
    def from_json_line(cls, line: str) -> "ControlMessage":
        payload = _payload(line)
        _kind(payload, cls.kind)
        version, sequence, sent_at, mode = _mode_envelope(payload)
        message = cls(
            version,
            sequence,
            sent_at,
            mode,
            _finite(payload.get("approach_gap_m"), "approach_gap_m"),
            _finite(payload.get("twist_angle_rad"), "twist_angle_rad"),
            payload.get("refresh_only", False),
        )
        message._validate()
        return message


@dataclass(frozen=True)
class StateMessage(_JsonMessage):
    kind: ClassVar[str] = "state"
    version: int
    sequence: int
    sent_at: float
    joint_q: tuple[float, ...]
    imu_wxyz: tuple[float, ...]

    def _validate(self) -> None:
        _envelope(asdict(self))
        if not isinstance(self.joint_q, tuple) or len(self.joint_q) != 31:
            raise ProtocolError("joint_q must contain exactly 31 values")
        tuple(_finite(value, "joint_q") for value in self.joint_q)
        if not isinstance(self.imu_wxyz, tuple) or len(self.imu_wxyz) != 4:
            raise ProtocolError("imu_wxyz must contain exactly 4 values")
        tuple(_finite(value, "imu_wxyz") for value in self.imu_wxyz)

    @classmethod
    def from_json_line(cls, line: str) -> "StateMessage":
        payload = _payload(line)
        _kind(payload, cls.kind)
        version, sequence, sent_at = _envelope(payload)
        raw_joint_q = payload.get("joint_q")
        raw_imu_wxyz = payload.get("imu_wxyz")
        if not isinstance(raw_joint_q, (list, tuple)):
            raise ProtocolError("joint_q must contain exactly 31 values")
        if not isinstance(raw_imu_wxyz, (list, tuple)):
            raise ProtocolError("imu_wxyz must contain exactly 4 values")
        message = cls(
            version,
            sequence,
            sent_at,
            tuple(_finite(value, "joint_q") for value in raw_joint_q),
            tuple(_finite(value, "imu_wxyz") for value in raw_imu_wxyz),
        )
        message._validate()
        return message


@dataclass(frozen=True)
class TargetMessage(_JsonMessage):
    kind: ClassVar[str] = "target"
    version: int
    sequence: int
    sent_at: float
    mode: PalmMode
    source_state_sequence: int
    source_state_at: float
    arm_q: tuple[float, ...]
    approach_max_m: float
    valid: bool
    reason: str
    requested_twist_angle_rad: float | None = None
    applied_twist_angle_rad: float | None = None
    limit_reason: str = ""

    def _validate(self) -> None:
        _mode_envelope(asdict(self))
        if (
            isinstance(self.source_state_sequence, bool)
            or not isinstance(self.source_state_sequence, int)
            or self.source_state_sequence < 0
        ):
            raise ProtocolError("source_state_sequence must be a non-negative integer")
        _finite(self.source_state_at, "source_state_at")
        if len(self.arm_q) != 14:
            raise ProtocolError("arm_q must contain exactly 14 values")
        tuple(_finite(value, "arm_q") for value in self.arm_q)
        if _finite(self.approach_max_m, "approach_max_m") < 0.0:
            raise ProtocolError("approach_max_m must be non-negative")
        if not isinstance(self.valid, bool):
            raise ProtocolError("valid must be boolean")
        if not isinstance(self.reason, str):
            raise ProtocolError("reason must be a string")
        if self.valid and self.reason:
            raise ProtocolError("valid target reason must be empty")
        for name in ("requested_twist_angle_rad", "applied_twist_angle_rad"):
            if getattr(self, name) is not None:
                _finite(getattr(self, name), name)
        if not isinstance(self.limit_reason, str):
            raise ProtocolError("limit_reason must be a string")

    @classmethod
    def from_json_line(cls, line: str) -> "TargetMessage":
        payload = _payload(line)
        _kind(payload, cls.kind)
        version, sequence, sent_at, mode = _mode_envelope(payload)
        raw_arm = payload.get("arm_q")
        if not isinstance(raw_arm, (list, tuple)):
            raise ProtocolError("arm_q must contain exactly 14 values")
        message = cls(
            version,
            sequence,
            sent_at,
            mode,
            payload.get("source_state_sequence"),
            _finite(payload.get("source_state_at"), "source_state_at"),
            tuple(_finite(value, "arm_q") for value in raw_arm),
            _finite(payload.get("approach_max_m"), "approach_max_m"),
            payload.get("valid"),
            payload.get("reason"),
            payload.get("requested_twist_angle_rad"),
            payload.get("applied_twist_angle_rad"),
            payload.get("limit_reason", ""),
        )
        message._validate()
        return message


def parse_worker_request(line: str) -> StateMessage | ControlMessage:
    payload = _payload(line)
    kind = payload.get("kind")
    if kind == StateMessage.kind:
        return StateMessage.from_json_line(line)
    if kind == ControlMessage.kind:
        return ControlMessage.from_json_line(line)
    raise ProtocolError("worker request kind must be state or control")


def parse_worker_response(line: str) -> TargetMessage:
    payload = _payload(line)
    if payload.get("kind") != TargetMessage.kind:
        raise ProtocolError("worker response kind must be target")
    return TargetMessage.from_json_line(line)
