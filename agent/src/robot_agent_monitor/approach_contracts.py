"""Typed input and output boundaries for visual approach monitoring."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .contracts import TraceLoadError, TransportKind


class CameraId(StrEnum):
    LEFT_WRIST = "LEFT_WRIST"
    RIGHT_WRIST = "RIGHT_WRIST"


class TrackingState(StrEnum):
    VISIBLE = "VISIBLE"
    PARTIAL = "PARTIAL"
    LOST = "LOST"


class ApproachActiveSkill(StrEnum):
    NONE = "NONE"
    VLA_APPROACH = "VLA_APPROACH"


class VlaStatus(StrEnum):
    RUNNING = "RUNNING"
    STOP_REQUESTED = "STOP_REQUESTED"
    STOPPED = "STOPPED"
    STOP_FAILED = "STOP_FAILED"


class ApproachPhase(StrEnum):
    WAITING = "WAITING"
    APPROACHING = "APPROACHING"
    APPROACH_READY = "APPROACH_READY"
    VLA_STOPPING = "VLA_STOPPING"
    READY_STABLE = "READY_STABLE"
    UNKNOWN = "UNKNOWN"
    REAPPROACH_REQUIRED = "REAPPROACH_REQUIRED"


class ApproachStatus(StrEnum):
    RUNNING = "RUNNING"
    READY = "READY"
    SUCCEEDED = "SUCCEEDED"
    UNKNOWN = "UNKNOWN"
    FAILED = "FAILED"


class ApproachReason(StrEnum):
    NONE = "NONE"
    MISSING_REQUIRED_OBSERVATION = "MISSING_REQUIRED_OBSERVATION"
    STALE = "STALE"
    OBSERVATION_UNSYNCED = "OBSERVATION_UNSYNCED"
    MARKER_NOT_VISIBLE = "MARKER_NOT_VISIBLE"
    SCENE_NOT_VISIBLE = "SCENE_NOT_VISIBLE"
    BOX_DISPLACED = "BOX_DISPLACED"
    REFERENCE_VIEW_ERROR = "REFERENCE_VIEW_ERROR"
    BILATERAL_GRASP_POSE_REACHED = "BILATERAL_GRASP_POSE_REACHED"
    VLA_STOP_REQUESTED = "VLA_STOP_REQUESTED"
    VLA_STOP_TIMEOUT = "VLA_STOP_TIMEOUT"
    VLA_STOP_FAILED = "VLA_STOP_FAILED"
    POSE_LOST_AFTER_STOP = "POSE_LOST_AFTER_STOP"
    READY_STABLE = "READY_STABLE"


@dataclass(frozen=True, slots=True)
class MarkerObservation:
    schema_version: str
    camera_id: CameraId
    frame_id: str
    seq: int
    capture_t_s: float
    target_id: str
    reference_id: str
    tracking_state: TrackingState
    center_error_uv: tuple[float, float] | None
    scale_error: float | None
    rotation_error_rad: float | None
    perspective_error: float | None
    quality_flags: tuple[str, ...]
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.extra,
            "schema_version": self.schema_version,
            "camera_id": self.camera_id.value,
            "frame_id": self.frame_id,
            "seq": self.seq,
            "capture_t_s": self.capture_t_s,
            "target_id": self.target_id,
            "reference_id": self.reference_id,
            "tracking_state": self.tracking_state.value,
            "center_error_uv": (
                list(self.center_error_uv) if self.center_error_uv is not None else None
            ),
            "scale_error": self.scale_error,
            "rotation_error_rad": self.rotation_error_rad,
            "perspective_error": self.perspective_error,
            "quality_flags": list(self.quality_flags),
        }


@dataclass(frozen=True, slots=True)
class TorsoSceneObservation:
    schema_version: str
    frame_id: str
    seq: int
    capture_t_s: float
    box_visible: bool
    box_displaced_before_grasp: bool
    scene_occluded: bool
    quality_flags: tuple[str, ...]
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.extra,
            "schema_version": self.schema_version,
            "frame_id": self.frame_id,
            "seq": self.seq,
            "capture_t_s": self.capture_t_s,
            "box_visible": self.box_visible,
            "box_displaced_before_grasp": self.box_displaced_before_grasp,
            "scene_occluded": self.scene_occluded,
            "quality_flags": list(self.quality_flags),
        }


@dataclass(frozen=True, slots=True)
class ApproachSample:
    schema_version: str
    run_id: str
    data_origin: str
    source_id: str
    seq: int
    t_s: float
    active_skill: ApproachActiveSkill
    left: MarkerObservation | None
    right: MarkerObservation | None
    torso: TorsoSceneObservation | None
    vla_status: VlaStatus
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            **self.extra,
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "data_origin": self.data_origin,
            "source_id": self.source_id,
            "seq": self.seq,
            "t_s": self.t_s,
            "active_skill": self.active_skill.value,
            "left": self.left.to_dict() if self.left is not None else None,
            "right": self.right.to_dict() if self.right is not None else None,
            "torso": self.torso.to_dict() if self.torso is not None else None,
            "vla_status": self.vla_status.value,
        }


@dataclass(frozen=True, slots=True)
class ApproachEvidenceItem:
    rule: str
    values: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {"rule": self.rule, "values": self.values}


@dataclass(frozen=True, slots=True)
class StopTicket:
    ticket_id: str
    event_id: str
    deadline_t_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "ticket_id": self.ticket_id,
            "event_id": self.event_id,
            "deadline_t_s": self.deadline_t_s,
        }


@dataclass(frozen=True, slots=True)
class ApproachSnapshot:
    output_schema_version: str
    monitor_kind: str
    monitor_version: str
    config_version: str
    run_id: str
    seq: int
    t_s: float
    phase: ApproachPhase
    status: ApproachStatus
    primary_reason: ApproachReason
    transition_allowed: bool
    event_id: str | None
    uncertain: bool
    uncertainty_reasons: tuple[str, ...]
    evidence: tuple[ApproachEvidenceItem, ...]
    stop_ticket: StopTicket | None = None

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
            "primary_reason": self.primary_reason.value,
            "transition_allowed": self.transition_allowed,
            "event_id": self.event_id,
            "uncertain": self.uncertain,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "evidence": [item.to_dict() for item in self.evidence],
            "stop_ticket": (
                self.stop_ticket.to_dict() if self.stop_ticket is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class ApproachRunMetadata:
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
class ApproachRun:
    metadata: ApproachRunMetadata
    samples: tuple[ApproachSample, ...]


_SAMPLE_FIELDS = {
    "schema_version",
    "run_id",
    "data_origin",
    "source_id",
    "seq",
    "t_s",
    "active_skill",
    "left",
    "right",
    "torso",
    "vla_status",
}
_MARKER_FIELDS = {
    "schema_version",
    "camera_id",
    "frame_id",
    "seq",
    "capture_t_s",
    "target_id",
    "reference_id",
    "tracking_state",
    "center_error_uv",
    "scale_error",
    "rotation_error_rad",
    "perspective_error",
    "quality_flags",
}
_TORSO_FIELDS = {
    "schema_version",
    "frame_id",
    "seq",
    "capture_t_s",
    "box_visible",
    "box_displaced_before_grasp",
    "scene_occluded",
    "quality_flags",
}


def _nonempty_string(
    payload: dict[str, Any], name: str, line_number: int | None, prefix: str = ""
) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value:
        raise TraceLoadError(f"{prefix}{name} must be a non-empty string", line_number)
    return value


def _finite_number(
    value: object, name: str, line_number: int | None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceLoadError(f"{name} must be a finite number", line_number)
    number = float(value)
    if not math.isfinite(number):
        raise TraceLoadError(f"{name} must be a finite number", line_number)
    return number


def _nonnegative_int(
    payload: dict[str, Any], name: str, line_number: int | None, prefix: str = ""
) -> int:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceLoadError(
            f"{prefix}{name} must be a non-negative integer", line_number
        )
    return value


def _quality_flags(
    value: object, name: str, line_number: int | None
) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TraceLoadError(f"{name} must be a list of strings", line_number)
    return tuple(value)


def _required_bool(
    payload: dict[str, Any], name: str, line_number: int | None, prefix: str
) -> bool:
    value = payload.get(name)
    if not isinstance(value, bool):
        raise TraceLoadError(f"{prefix}{name} must be a JSON boolean", line_number)
    return value


def _enum_value(
    enum_type: type[StrEnum], value: object, name: str, line_number: int | None
) -> StrEnum:
    try:
        return enum_type(value)
    except (TypeError, ValueError):
        raise TraceLoadError(f"{name} is not recognized", line_number) from None


def _parse_marker(
    payload: object,
    expected_camera: CameraId,
    sample_t_s: float,
    line_number: int | None,
    side: str,
) -> MarkerObservation | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise TraceLoadError(f"{side} must be an object or null", line_number)
    if payload.get("schema_version") != "0.1":
        raise TraceLoadError(f"{side}.schema_version must be '0.1'", line_number)

    raw_camera = payload.get("camera_id")
    if raw_camera != expected_camera.value:
        raise TraceLoadError(
            f"{side}.camera_id must be {expected_camera.value}", line_number
        )
    seq = _nonnegative_int(payload, "seq", line_number, f"{side}.")
    capture_t_s = _finite_number(
        payload.get("capture_t_s"), f"{side}.capture_t_s", line_number
    )
    if capture_t_s < 0 or capture_t_s > sample_t_s:
        raise TraceLoadError(
            f"{side}.capture_t_s must be non-negative and not after t_s",
            line_number,
        )
    tracking_state = _enum_value(
        TrackingState,
        payload.get("tracking_state"),
        f"{side}.tracking_state",
        line_number,
    )

    center_raw = payload.get("center_error_uv")
    center_error: tuple[float, float] | None
    if center_raw is None:
        center_error = None
    elif not isinstance(center_raw, list) or len(center_raw) != 2:
        raise TraceLoadError(
            f"{side}.center_error_uv must contain two finite numbers", line_number
        )
    else:
        center_error = (
            _finite_number(center_raw[0], f"{side}.center_error_uv[0]", line_number),
            _finite_number(center_raw[1], f"{side}.center_error_uv[1]", line_number),
        )

    metrics: dict[str, float | None] = {}
    for name in ("scale_error", "rotation_error_rad", "perspective_error"):
        value = payload.get(name)
        metrics[name] = (
            None
            if value is None
            else _finite_number(value, f"{side}.{name}", line_number)
        )

    if tracking_state is TrackingState.VISIBLE:
        if center_error is None:
            raise TraceLoadError(
                f"{side}.center_error_uv is required when VISIBLE", line_number
            )
        for name, value in metrics.items():
            if value is None:
                raise TraceLoadError(
                    f"{side}.{name} is required when VISIBLE", line_number
                )

    return MarkerObservation(
        schema_version="0.1",
        camera_id=expected_camera,
        frame_id=_nonempty_string(payload, "frame_id", line_number, f"{side}."),
        seq=seq,
        capture_t_s=capture_t_s,
        target_id=_nonempty_string(payload, "target_id", line_number, f"{side}."),
        reference_id=_nonempty_string(
            payload, "reference_id", line_number, f"{side}."
        ),
        tracking_state=tracking_state,  # type: ignore[arg-type]
        center_error_uv=center_error,
        scale_error=metrics["scale_error"],
        rotation_error_rad=metrics["rotation_error_rad"],
        perspective_error=metrics["perspective_error"],
        quality_flags=_quality_flags(
            payload.get("quality_flags"), f"{side}.quality_flags", line_number
        ),
        extra={key: value for key, value in payload.items() if key not in _MARKER_FIELDS},
    )


def _parse_torso(
    payload: object, sample_t_s: float, line_number: int | None
) -> TorsoSceneObservation | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise TraceLoadError("torso must be an object or null", line_number)
    if payload.get("schema_version") != "0.1":
        raise TraceLoadError("torso.schema_version must be '0.1'", line_number)
    capture_t_s = _finite_number(
        payload.get("capture_t_s"), "torso.capture_t_s", line_number
    )
    if capture_t_s < 0 or capture_t_s > sample_t_s:
        raise TraceLoadError(
            "torso.capture_t_s must be non-negative and not after t_s", line_number
        )
    return TorsoSceneObservation(
        schema_version="0.1",
        frame_id=_nonempty_string(payload, "frame_id", line_number, "torso."),
        seq=_nonnegative_int(payload, "seq", line_number, "torso."),
        capture_t_s=capture_t_s,
        box_visible=_required_bool(
            payload, "box_visible", line_number, "torso."
        ),
        box_displaced_before_grasp=_required_bool(
            payload, "box_displaced_before_grasp", line_number, "torso."
        ),
        scene_occluded=_required_bool(
            payload, "scene_occluded", line_number, "torso."
        ),
        quality_flags=_quality_flags(
            payload.get("quality_flags"), "torso.quality_flags", line_number
        ),
        extra={key: value for key, value in payload.items() if key not in _TORSO_FIELDS},
    )


def parse_approach_sample(
    payload: object, line_number: int | None = None
) -> ApproachSample:
    """Parse one strict approach sample while retaining future fields."""

    if not isinstance(payload, dict):
        raise TraceLoadError("sample must be a JSON object", line_number)
    if payload.get("schema_version") != "0.1":
        raise TraceLoadError("schema_version must be '0.1'", line_number)
    t_s = _finite_number(payload.get("t_s"), "t_s", line_number)
    if t_s < 0:
        raise TraceLoadError("t_s must be non-negative", line_number)

    active_skill = _enum_value(
        ApproachActiveSkill,
        payload.get("active_skill"),
        "active_skill",
        line_number,
    )
    vla_status = _enum_value(
        VlaStatus, payload.get("vla_status"), "vla_status", line_number
    )
    return ApproachSample(
        schema_version="0.1",
        run_id=_nonempty_string(payload, "run_id", line_number),
        data_origin=_nonempty_string(payload, "data_origin", line_number),
        source_id=_nonempty_string(payload, "source_id", line_number),
        seq=_nonnegative_int(payload, "seq", line_number),
        t_s=t_s,
        active_skill=active_skill,  # type: ignore[arg-type]
        left=_parse_marker(
            payload.get("left"), CameraId.LEFT_WRIST, t_s, line_number, "left"
        ),
        right=_parse_marker(
            payload.get("right"), CameraId.RIGHT_WRIST, t_s, line_number, "right"
        ),
        torso=_parse_torso(payload.get("torso"), t_s, line_number),
        vla_status=vla_status,  # type: ignore[arg-type]
        extra={key: value for key, value in payload.items() if key not in _SAMPLE_FIELDS},
    )
