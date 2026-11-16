"""Tracker mount calibration and chest-relative neutral-delta mapping."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.realtime.tracker_packet import TrackerPacket, TrackerRole
from igris_pyroki.realtime.transforms import (
    compose_pose,
    quaternion_angle,
    quaternion_conjugate,
    quaternion_multiply,
    relative_pose,
)
from igris_pyroki.workspace import FixedWaistWorkspace


_MOUNT_CONFIG_KEYS = {
    "version",
    "chest_serial",
    "left_serial",
    "right_serial",
    "chest_tracker_to_body",
    "left_tracker_to_wrist",
    "right_tracker_to_wrist",
    "axis_map",
}
_POSE_KEYS = {"position", "wxyz"}


def _nonempty(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _pose_from_json(raw: object, label: str) -> Pose:
    if not isinstance(raw, dict) or set(raw) != _POSE_KEYS:
        raise ValueError(f"{label} keys do not match pose schema")
    return Pose(raw["position"], raw["wxyz"])


@dataclass(frozen=True)
class MountConfiguration:
    version: str
    chest_serial: str
    left_serial: str
    right_serial: str
    chest_tracker_to_body: Pose
    left_tracker_to_wrist: Pose
    right_tracker_to_wrist: Pose
    axis_map: np.ndarray

    def __post_init__(self) -> None:
        for name in ("version", "chest_serial", "left_serial", "right_serial"):
            _nonempty(getattr(self, name), name)
        if len({self.chest_serial, self.left_serial, self.right_serial}) != 3:
            raise ValueError("tracker serials must be unique")
        for name in (
            "chest_tracker_to_body",
            "left_tracker_to_wrist",
            "right_tracker_to_wrist",
        ):
            if not isinstance(getattr(self, name), Pose):
                raise ValueError(f"{name} must be a Pose")
        raw_axis_map = np.asarray(self.axis_map)
        if raw_axis_map.dtype.kind == "b":
            raise ValueError("axis_map must be a finite 3x3 rotation matrix")
        try:
            axis_map = np.array(self.axis_map, dtype=np.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("axis_map must be a finite 3x3 rotation matrix") from exc
        if (
            axis_map.shape != (3, 3)
            or not np.isfinite(axis_map).all()
            or not np.allclose(axis_map.T @ axis_map, np.eye(3), atol=1.0e-9)
            or not np.isclose(np.linalg.det(axis_map), 1.0, atol=1.0e-9)
        ):
            raise ValueError("axis_map must be a finite 3x3 rotation matrix")
        axis_map.setflags(write=False)
        object.__setattr__(self, "axis_map", axis_map)

    @classmethod
    def identity(
        cls,
        *,
        chest_serial: str,
        left_serial: str,
        right_serial: str,
    ) -> "MountConfiguration":
        identity = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        return cls(
            "identity-v1",
            chest_serial,
            left_serial,
            right_serial,
            identity,
            identity,
            identity,
            np.eye(3),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "MountConfiguration":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("mount config is not valid JSON") from exc
        if not isinstance(raw, dict) or set(raw) != _MOUNT_CONFIG_KEYS:
            raise ValueError("mount config keys do not match schema")
        return cls(
            version=raw["version"],
            chest_serial=raw["chest_serial"],
            left_serial=raw["left_serial"],
            right_serial=raw["right_serial"],
            chest_tracker_to_body=_pose_from_json(
                raw["chest_tracker_to_body"], "chest_tracker_to_body"
            ),
            left_tracker_to_wrist=_pose_from_json(
                raw["left_tracker_to_wrist"], "left_tracker_to_wrist"
            ),
            right_tracker_to_wrist=_pose_from_json(
                raw["right_tracker_to_wrist"], "right_tracker_to_wrist"
            ),
            axis_map=raw["axis_map"],
        )

    @property
    def serials(self) -> dict[TrackerRole, str]:
        return {
            TrackerRole.CHEST: self.chest_serial,
            TrackerRole.LEFT_WRIST: self.left_serial,
            TrackerRole.RIGHT_WRIST: self.right_serial,
        }


@dataclass(frozen=True)
class NeutralMapperConfig:
    capture_duration_s: float = 2.0
    position_scale: float = 1.0
    max_position_jump_m: float = 0.08
    max_orientation_jump_rad: float = math.radians(25.0)

    def __post_init__(self) -> None:
        for name in (
            "capture_duration_s",
            "position_scale",
            "max_position_jump_m",
            "max_orientation_jump_rad",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class NeutralMapResult:
    accepted: bool
    reasons: tuple[str, ...]
    targets: UpperBodyPoses
    source_sequence: int
    source_timestamp_ns: int


def _mean_pose(values: Sequence[Pose]) -> Pose:
    positions = np.mean(np.stack([value.position for value in values]), axis=0)
    reference = values[0].wxyz
    quaternions = np.stack(
        [value.wxyz if np.dot(reference, value.wxyz) >= 0.0 else -value.wxyz for value in values]
    )
    return Pose(positions, np.mean(quaternions, axis=0))


class NeutralMapper:
    """Map mounted tracker motion onto fixed-torso robot-neutral wrist poses."""

    def __init__(
        self,
        mounts: MountConfiguration,
        robot_neutral: RobotConfiguration,
        robot_home_targets: UpperBodyPoses,
        *,
        workspace: FixedWaistWorkspace | None = None,
        config: NeutralMapperConfig | None = None,
    ) -> None:
        if not isinstance(mounts, MountConfiguration):
            raise ValueError("mounts must be a MountConfiguration")
        if not isinstance(robot_neutral, RobotConfiguration):
            raise ValueError("robot_neutral must be a RobotConfiguration")
        if not isinstance(robot_home_targets, UpperBodyPoses):
            raise ValueError("robot_home_targets must be UpperBodyPoses")
        self.mounts = mounts
        self.robot_neutral = robot_neutral
        self.robot_home_targets = robot_home_targets
        self.workspace = workspace or FixedWaistWorkspace.igris_default()
        self.config = config or NeutralMapperConfig()
        self._neutral_relative: dict[TrackerRole, Pose] | None = None
        self._last_relative: dict[TrackerRole, Pose] | None = None
        self._session_id: str | None = None
        self._last_target = robot_home_targets

    @property
    def captured(self) -> bool:
        return self._neutral_relative is not None

    def _semantic_poses(self, packet: TrackerPacket) -> dict[TrackerRole, Pose]:
        records = packet.by_role
        return {
            TrackerRole.CHEST: compose_pose(
                records[TrackerRole.CHEST].pose,
                self.mounts.chest_tracker_to_body,
            ),
            TrackerRole.LEFT_WRIST: compose_pose(
                records[TrackerRole.LEFT_WRIST].pose,
                self.mounts.left_tracker_to_wrist,
            ),
            TrackerRole.RIGHT_WRIST: compose_pose(
                records[TrackerRole.RIGHT_WRIST].pose,
                self.mounts.right_tracker_to_wrist,
            ),
        }

    def _relative_wrists(self, packet: TrackerPacket) -> dict[TrackerRole, Pose]:
        poses = self._semantic_poses(packet)
        chest = poses[TrackerRole.CHEST]
        return {
            TrackerRole.LEFT_WRIST: relative_pose(
                chest, poses[TrackerRole.LEFT_WRIST]
            ),
            TrackerRole.RIGHT_WRIST: relative_pose(
                chest, poses[TrackerRole.RIGHT_WRIST]
            ),
        }

    def _packet_reasons(self, packet: TrackerPacket) -> tuple[str, ...]:
        records = packet.by_role
        invalid = tuple(
            f"{role.value}_invalid" for role in TrackerRole if not records[role].valid
        )
        if invalid:
            return invalid
        if any(records[role].serial != serial for role, serial in self.mounts.serials.items()):
            return ("tracker_serial_mismatch",)
        return ()

    def capture(self, packets: Sequence[TrackerPacket]) -> None:
        values = tuple(packets)
        if len(values) < 2:
            raise RuntimeError("VR neutral requires a two-second capture window")
        if not all(isinstance(packet, TrackerPacket) for packet in values):
            raise ValueError("capture packets must be TrackerPacket values")
        duration_ns = values[-1].source_timestamp_ns - values[0].source_timestamp_ns
        if duration_ns < int(self.config.capture_duration_s * 1.0e9):
            raise RuntimeError("VR neutral requires a two-second capture window")
        session_id = values[0].session_id
        previous_sequence: int | None = None
        previous_timestamp: int | None = None
        relatives: list[dict[TrackerRole, Pose]] = []
        for packet in values:
            reasons = self._packet_reasons(packet)
            if reasons:
                raise RuntimeError("VR neutral tracker validation failed: " + ",".join(reasons))
            if packet.session_id != session_id:
                raise RuntimeError("VR neutral capture session changed")
            if previous_sequence is not None and packet.sequence <= previous_sequence:
                raise RuntimeError("VR neutral capture sequence must increase")
            if previous_timestamp is not None and packet.source_timestamp_ns <= previous_timestamp:
                raise RuntimeError("VR neutral capture timestamps must increase")
            current = self._relative_wrists(packet)
            if relatives:
                jump_reasons = self._jump_reasons(relatives[-1], current)
                if jump_reasons:
                    raise RuntimeError(
                        "VR neutral trackers are not stable: " + ",".join(jump_reasons)
                    )
            relatives.append(current)
            previous_sequence = packet.sequence
            previous_timestamp = packet.source_timestamp_ns
        self._neutral_relative = {
            role: _mean_pose([value[role] for value in relatives])
            for role in (TrackerRole.LEFT_WRIST, TrackerRole.RIGHT_WRIST)
        }
        self._last_relative = dict(self._neutral_relative)
        self._session_id = session_id
        self._last_target = self.robot_home_targets

    def _jump_reasons(
        self,
        previous: dict[TrackerRole, Pose],
        current: dict[TrackerRole, Pose],
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        for role, side in (
            (TrackerRole.LEFT_WRIST, "left"),
            (TrackerRole.RIGHT_WRIST, "right"),
        ):
            if (
                np.linalg.norm(current[role].position - previous[role].position)
                > self.config.max_position_jump_m
            ):
                reasons.append(f"{side}_position_jump")
            if (
                quaternion_angle(current[role].wxyz, previous[role].wxyz)
                > self.config.max_orientation_jump_rad
            ):
                reasons.append(f"{side}_orientation_jump")
        return tuple(reasons)

    def _map_wrist(self, role: TrackerRole, current: Pose, robot_home: Pose) -> Pose:
        assert self._neutral_relative is not None
        neutral = self._neutral_relative[role]
        position_delta = (
            self.mounts.axis_map @ (current.position - neutral.position)
        ) * self.config.position_scale
        orientation_delta = quaternion_multiply(
            quaternion_conjugate(neutral.wxyz), current.wxyz
        )
        return Pose(
            robot_home.position + position_delta,
            quaternion_multiply(robot_home.wxyz, orientation_delta),
        )

    def _rejected(self, packet: TrackerPacket, reasons: tuple[str, ...]) -> NeutralMapResult:
        return NeutralMapResult(
            False,
            reasons,
            self._last_target,
            packet.sequence,
            packet.source_timestamp_ns,
        )

    def map(self, packet: TrackerPacket) -> NeutralMapResult:
        if not isinstance(packet, TrackerPacket):
            raise ValueError("packet must be a TrackerPacket")
        if not self.captured:
            return self._rejected(packet, ("neutral_not_captured",))
        reasons = self._packet_reasons(packet)
        if reasons:
            if reasons == ("tracker_serial_mismatch",):
                self._neutral_relative = None
                self._last_relative = None
                self._session_id = None
            return self._rejected(packet, reasons)
        if packet.session_id != self._session_id:
            self._neutral_relative = None
            self._last_relative = None
            self._session_id = None
            return self._rejected(packet, ("tracker_session_changed",))

        current = self._relative_wrists(packet)
        assert self._last_relative is not None
        reasons = self._jump_reasons(self._last_relative, current)
        if reasons:
            return self._rejected(packet, reasons)
        candidate = UpperBodyPoses(
            torso=self.robot_home_targets.torso,
            left=self._map_wrist(
                TrackerRole.LEFT_WRIST,
                current[TrackerRole.LEFT_WRIST],
                self.robot_home_targets.left,
            ),
            right=self._map_wrist(
                TrackerRole.RIGHT_WRIST,
                current[TrackerRole.RIGHT_WRIST],
                self.robot_home_targets.right,
            ),
        )
        workspace = self.workspace.check(candidate.left, candidate.right)
        if not workspace.accepted:
            return self._rejected(packet, workspace.reasons)
        self._last_relative = current
        self._last_target = candidate
        return NeutralMapResult(
            True,
            (),
            candidate,
            packet.sequence,
            packet.source_timestamp_ns,
        )
