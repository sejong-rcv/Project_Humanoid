"""Versioned, immutable tracker packets shared by VR bridge processes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from types import MappingProxyType
from typing import Any, Mapping

from igris_pyroki.geometry import Pose


_PACKET_KEYS = {
    "schema_version",
    "sequence",
    "source_timestamp_ns",
    "sent_timestamp_ns",
    "tracking_universe",
    "session_id",
    "trackers",
}
_TRACKER_KEYS = {"role", "serial", "valid", "position", "wxyz"}


class TrackerRole(str, Enum):
    """Stable semantic identity for the three supported trackers."""

    CHEST = "chest"
    LEFT_WRIST = "left_wrist"
    RIGHT_WRIST = "right_wrist"


def _nonnegative_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


@dataclass(frozen=True)
class TrackedPose:
    """One role-bound tracker observation."""

    role: TrackerRole
    serial: str
    valid: bool
    pose: Pose

    def __post_init__(self) -> None:
        if not isinstance(self.role, TrackerRole):
            raise ValueError("role must be a TrackerRole")
        _nonempty_string(self.serial, "serial")
        if not isinstance(self.valid, bool):
            raise ValueError("valid must be a boolean")
        if not isinstance(self.pose, Pose):
            raise ValueError("pose must be a Pose")


@dataclass(frozen=True)
class TrackerPacket:
    """Schema-versioned sample from a single tracker bridge session."""

    schema_version: int
    sequence: int
    source_timestamp_ns: int
    sent_timestamp_ns: int
    tracking_universe: str
    session_id: str
    trackers: tuple[TrackedPose, ...]

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema version must be integer 1")
        _nonnegative_integer(self.sequence, "sequence")
        _nonnegative_integer(self.source_timestamp_ns, "source timestamp")
        _nonnegative_integer(self.sent_timestamp_ns, "sent timestamp")
        if self.sent_timestamp_ns < self.source_timestamp_ns:
            raise ValueError("sent timestamp cannot be before source timestamp")
        if self.tracking_universe != "standing":
            raise ValueError("tracking universe must be standing")
        _nonempty_string(self.session_id, "session_id")

        try:
            trackers = tuple(self.trackers)
        except TypeError as exc:
            raise ValueError("trackers must be an iterable of TrackedPose values") from exc
        if not all(isinstance(tracker, TrackedPose) for tracker in trackers):
            raise ValueError("trackers must contain TrackedPose values")
        roles = tuple(tracker.role for tracker in trackers)
        if len(trackers) != len(TrackerRole) or set(roles) != set(TrackerRole):
            raise ValueError("each tracker role must appear exactly once")
        object.__setattr__(self, "trackers", trackers)

    @property
    def by_role(self) -> Mapping[TrackerRole, TrackedPose]:
        """Return a read-only semantic-role view of this packet."""

        return MappingProxyType({tracker.role: tracker for tracker in self.trackers})


def _to_dict(packet: TrackerPacket) -> dict[str, Any]:
    if not isinstance(packet, TrackerPacket):
        raise ValueError("packet must be a TrackerPacket")
    return {
        "schema_version": packet.schema_version,
        "sequence": packet.sequence,
        "source_timestamp_ns": packet.source_timestamp_ns,
        "sent_timestamp_ns": packet.sent_timestamp_ns,
        "tracking_universe": packet.tracking_universe,
        "session_id": packet.session_id,
        "trackers": [
            {
                "role": tracker.role.value,
                "serial": tracker.serial,
                "valid": tracker.valid,
                "position": tracker.pose.position.tolist(),
                "wxyz": tracker.pose.wxyz.tolist(),
            }
            for tracker in packet.trackers
        ],
    }


def encode_tracker_packet(packet: TrackerPacket) -> bytes:
    """Encode a packet as canonical compact UTF-8 JSON."""

    return json.dumps(
        _to_dict(packet),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def decode_tracker_packet(payload: bytes | bytearray | memoryview) -> TrackerPacket:
    """Decode strict schema-version-1 JSON, normalizing wire errors."""

    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError("tracker JSON payload must be bytes-like")
    try:
        raw = json.loads(bytes(payload).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("tracker JSON payload is malformed") from exc
    if not isinstance(raw, dict) or set(raw) != _PACKET_KEYS:
        raise ValueError("tracker JSON keys do not match schema version 1")

    trackers_raw = raw["trackers"]
    if not isinstance(trackers_raw, list):
        raise ValueError("tracker JSON trackers must be a list")
    trackers: list[TrackedPose] = []
    try:
        for item in trackers_raw:
            if not isinstance(item, dict) or set(item) != _TRACKER_KEYS:
                raise ValueError("tracker keys do not match schema version 1")
            trackers.append(
                TrackedPose(
                    role=TrackerRole(item["role"]),
                    serial=item["serial"],
                    valid=item["valid"],
                    pose=Pose(item["position"], item["wxyz"]),
                )
            )
        return TrackerPacket(
            schema_version=raw["schema_version"],
            sequence=raw["sequence"],
            source_timestamp_ns=raw["source_timestamp_ns"],
            sent_timestamp_ns=raw["sent_timestamp_ns"],
            tracking_universe=raw["tracking_universe"],
            session_id=raw["session_id"],
            trackers=tuple(trackers),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("tracker JSON values do not match schema version 1") from exc
