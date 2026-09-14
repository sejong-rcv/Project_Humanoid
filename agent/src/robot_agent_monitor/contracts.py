"""Typed boundaries for trace inputs and monitor outputs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ActiveSkill(StrEnum):
    NONE = "NONE"
    OBSERVE_OBJECT = "OBSERVE_OBJECT"
    GRASP_OBJECT = "GRASP_OBJECT"
    LIFT_AND_HOLD = "LIFT_AND_HOLD"
    SETDOWN_OBJECT = "SETDOWN_OBJECT"


class Phase(StrEnum):
    IDLE = "IDLE"
    OBSERVE = "OBSERVE"
    GRASP = "GRASP"
    LIFT = "LIFT"
    HOLD = "HOLD"
    SETDOWN = "SETDOWN"
    DONE = "DONE"
    UNKNOWN = "UNKNOWN"


class MonitorStatus(StrEnum):
    RUNNING = "RUNNING"
    STALLED = "STALLED"
    FAILED = "FAILED"
    DONE = "DONE"
    UNKNOWN = "UNKNOWN"


class ReasonCode(StrEnum):
    SLIP_DETECTED = "SLIP_DETECTED"
    GRASP_LOST = "GRASP_LOST"
    LIFT_STALLED = "LIFT_STALLED"
    SENSOR_STALE = "SENSOR_STALE"
    MISSING_REQUIRED_SIGNAL = "MISSING_REQUIRED_SIGNAL"
    HOLD_NOT_COMPLETED = "HOLD_NOT_COMPLETED"
    TASK_COMPLETED = "TASK_COMPLETED"


class TransportKind(StrEnum):
    BUILTIN_SCENARIO = "BUILTIN_SCENARIO"
    JSONL_REPLAY = "JSONL_REPLAY"


@dataclass(frozen=True, slots=True)
class Signals:
    sensor_age_s: float | None = None
    object_visible: bool | None = None
    lift_delta_m: float | None = None
    vertical_speed_mps: float | None = None
    support_contact: bool | None = None
    bilateral_grasp_confirmed: bool | None = None
    grasp_released: bool | None = None
    slip_detected: bool | None = None
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TraceSample:
    schema_version: str
    run_id: str
    data_origin: str
    source_id: str
    seq: int
    t_s: float
    active_skill: ActiveSkill
    signals: Signals
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        signal_values = {
            **self.signals.extra,
            "sensor_age_s": self.signals.sensor_age_s,
            "object_visible": self.signals.object_visible,
            "lift_delta_m": self.signals.lift_delta_m,
            "vertical_speed_mps": self.signals.vertical_speed_mps,
            "support_contact": self.signals.support_contact,
            "bilateral_grasp_confirmed": self.signals.bilateral_grasp_confirmed,
            "grasp_released": self.signals.grasp_released,
            "slip_detected": self.signals.slip_detected,
        }
        return {
            **self.extra,
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "data_origin": self.data_origin,
            "source_id": self.source_id,
            "seq": self.seq,
            "t_s": self.t_s,
            "active_skill": self.active_skill.value,
            "signals": signal_values,
        }


@dataclass(frozen=True, slots=True)
class TraceRunMetadata:
    run_id: str
    data_origin: str
    source_id: str
    transport_kind: TransportKind

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "data_origin": self.data_origin,
            "source_id": self.source_id,
            "transport_kind": self.transport_kind.value,
        }


@dataclass(frozen=True, slots=True)
class TraceRun:
    metadata: TraceRunMetadata
    samples: tuple[TraceSample, ...]


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    rule: str
    values: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {"rule": self.rule, "values": self.values}


@dataclass(frozen=True, slots=True)
class MonitorSnapshot:
    output_schema_version: str
    monitor_kind: str
    monitor_version: str
    config_version: str
    run_id: str
    seq: int
    t_s: float
    phase: Phase
    status: MonitorStatus
    primary_reason: ReasonCode | None
    findings: tuple[str, ...]
    uncertain: bool
    uncertainty_reasons: tuple[str, ...]
    evidence: tuple[EvidenceItem, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "output_schema_version": self.output_schema_version,
            "monitor_kind": self.monitor_kind,
            "monitor_version": self.monitor_version,
            "config_version": self.config_version,
            "run_id": self.run_id,
            "seq": self.seq,
            "t_s": self.t_s,
            "phase": self.phase.value,
            "status": self.status.value,
            "primary_reason": (
                self.primary_reason.value if self.primary_reason else None
            ),
            "findings": list(self.findings),
            "uncertain": self.uncertain,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "evidence": [item.to_dict() for item in self.evidence],
        }


class TraceLoadError(ValueError):
    """A trace payload failed schema or sequencing validation."""

    def __init__(self, reason: str, line_number: int | None = None) -> None:
        self.line_number = line_number
        self.reason = reason
        prefix = f"line {line_number}: " if line_number is not None else ""
        super().__init__(f"{prefix}{reason}")


_TOP_LEVEL_FIELDS = {
    "schema_version",
    "run_id",
    "data_origin",
    "source_id",
    "seq",
    "t_s",
    "active_skill",
    "signals",
}
_NUMERIC_SIGNALS = {"sensor_age_s", "lift_delta_m", "vertical_speed_mps"}
_BOOLEAN_SIGNALS = {
    "object_visible",
    "support_contact",
    "bilateral_grasp_confirmed",
    "grasp_released",
    "slip_detected",
}
_KNOWN_SIGNALS = _NUMERIC_SIGNALS | _BOOLEAN_SIGNALS


def _nonempty_string(
    payload: dict[str, Any], name: str, line_number: int | None
) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value:
        raise TraceLoadError(f"{name} must be a non-empty string", line_number)
    return value


def _finite_number(value: object, name: str, line_number: int | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceLoadError(f"{name} must be a finite number", line_number)
    number = float(value)
    if not math.isfinite(number):
        raise TraceLoadError(f"{name} must be a finite number", line_number)
    return number


def parse_trace_sample(
    payload: object, line_number: int | None = None
) -> TraceSample:
    """Parse one strict trace sample while retaining future fields."""

    if not isinstance(payload, dict):
        raise TraceLoadError("sample must be a JSON object", line_number)

    schema_version = payload.get("schema_version")
    if schema_version != "0.1":
        raise TraceLoadError("schema_version must be '0.1'", line_number)

    run_id = _nonempty_string(payload, "run_id", line_number)
    data_origin = _nonempty_string(payload, "data_origin", line_number)
    source_id = _nonempty_string(payload, "source_id", line_number)

    seq = payload.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise TraceLoadError("seq must be a non-negative integer", line_number)

    t_s = _finite_number(payload.get("t_s"), "t_s", line_number)
    if t_s < 0:
        raise TraceLoadError("t_s must be non-negative", line_number)

    raw_skill = payload.get("active_skill")
    try:
        active_skill = ActiveSkill(raw_skill)
    except (TypeError, ValueError):
        raise TraceLoadError("active_skill is not recognized", line_number) from None

    raw_signals = payload.get("signals")
    if not isinstance(raw_signals, dict):
        raise TraceLoadError("signals must be a JSON object", line_number)

    parsed_signals: dict[str, float | bool | None] = {}
    for name in _NUMERIC_SIGNALS:
        value = raw_signals.get(name)
        if value is None:
            parsed_signals[name] = None
            continue
        number = _finite_number(value, name, line_number)
        if name == "sensor_age_s" and number < 0:
            raise TraceLoadError("sensor_age_s must be non-negative", line_number)
        parsed_signals[name] = number

    for name in _BOOLEAN_SIGNALS:
        value = raw_signals.get(name)
        if value is not None and not isinstance(value, bool):
            raise TraceLoadError(f"{name} must be a JSON boolean", line_number)
        parsed_signals[name] = value

    signals = Signals(
        sensor_age_s=parsed_signals["sensor_age_s"],  # type: ignore[arg-type]
        object_visible=parsed_signals["object_visible"],  # type: ignore[arg-type]
        lift_delta_m=parsed_signals["lift_delta_m"],  # type: ignore[arg-type]
        vertical_speed_mps=parsed_signals["vertical_speed_mps"],  # type: ignore[arg-type]
        support_contact=parsed_signals["support_contact"],  # type: ignore[arg-type]
        bilateral_grasp_confirmed=parsed_signals["bilateral_grasp_confirmed"],  # type: ignore[arg-type]
        grasp_released=parsed_signals["grasp_released"],  # type: ignore[arg-type]
        slip_detected=parsed_signals["slip_detected"],  # type: ignore[arg-type]
        extra={key: value for key, value in raw_signals.items() if key not in _KNOWN_SIGNALS},
    )
    return TraceSample(
        schema_version="0.1",
        run_id=run_id,
        data_origin=data_origin,
        source_id=source_id,
        seq=seq,
        t_s=t_s,
        active_skill=active_skill,
        signals=signals,
        extra={key: value for key, value in payload.items() if key not in _TOP_LEVEL_FIELDS},
    )
