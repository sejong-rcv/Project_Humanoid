"""Chest-relative rigid-object reconstruction from two VR controllers."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose, UpperBodyPoses
from igris_pyroki._rigid import (
    compose_pose,
    inverse_pose,
    quaternion_angle,
    relative_pose,
    rotate_vector,
    slerp_wxyz,
)


@dataclass(frozen=True)
class VrControllerSample:
    poses: UpperBodyPoses
    source_timestamp_s: float
    received_at_s: float
    sequence: int
    valid: bool
    session_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.poses, UpperBodyPoses):
            raise ValueError("poses must be an UpperBodyPoses value")
        for name in ("source_timestamp_s", "received_at_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise ValueError("sequence must be a non-negative integer")
        if self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if type(self.valid) is not bool:
            raise ValueError("valid must be bool")
        if not isinstance(self.session_id, str) or not self.session_id:
            raise ValueError("session_id must be a non-empty string")


@dataclass(frozen=True)
class VirtualObjectFusionConfig:
    warning_position_m: float = 0.015
    block_position_m: float = 0.030
    warning_orientation_rad: float = math.radians(8.0)
    block_orientation_rad: float = math.radians(15.0)

    def __post_init__(self) -> None:
        for name in (
            "warning_position_m",
            "block_position_m",
            "warning_orientation_rad",
            "block_orientation_rad",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        if self.warning_position_m >= self.block_position_m:
            raise ValueError("position warning must be below block")
        if self.warning_orientation_rad >= self.block_orientation_rad:
            raise ValueError("orientation warning must be below block")


@dataclass(frozen=True)
class OperatorClosureError:
    position_m: float
    orientation_rad: float

    def __post_init__(self) -> None:
        for name in ("position_m", "orientation_rad"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class VirtualObjectLock:
    session_id: int
    source_session_id: str
    source_sequence: int
    chest_virtual_object: Pose
    virtual_object_controllers: HandPoses

    def __post_init__(self) -> None:
        if isinstance(self.session_id, bool) or self.session_id <= 0:
            raise ValueError("session_id must be a positive integer")
        if not isinstance(self.source_session_id, str) or not self.source_session_id:
            raise ValueError("source_session_id must be a non-empty string")
        if isinstance(self.source_sequence, bool) or self.source_sequence < 0:
            raise ValueError("source_sequence must be a non-negative integer")
        if not isinstance(self.chest_virtual_object, Pose):
            raise ValueError("chest_virtual_object must be a Pose")
        if not isinstance(self.virtual_object_controllers, HandPoses):
            raise ValueError("virtual_object_controllers must be HandPoses")


@dataclass(frozen=True)
class VirtualObjectFusionResult:
    pose: Pose
    delta: Pose
    success: bool
    reasons: tuple[str, ...]
    motion_scale: float
    closure: OperatorClosureError
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.pose, Pose) or not isinstance(self.delta, Pose):
            raise ValueError("pose and delta must be Pose values")
        if type(self.success) is not bool:
            raise ValueError("success must be bool")
        reasons = tuple(str(value) for value in self.reasons)
        if any(not value for value in reasons):
            raise ValueError("reasons must contain non-empty strings")
        object.__setattr__(self, "reasons", reasons)
        warnings = tuple(str(value) for value in self.warnings)
        if any(not value for value in warnings):
            raise ValueError("warnings must contain non-empty strings")
        object.__setattr__(self, "warnings", warnings)
        scale = float(self.motion_scale)
        if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError("motion_scale must be finite and in [0, 1]")
        object.__setattr__(self, "motion_scale", scale)
        if not isinstance(self.closure, OperatorClosureError):
            raise ValueError("closure must be an OperatorClosureError")


def _quaternion_from_matrix(rotation: np.ndarray) -> np.ndarray:
    """Convert one proper 3x3 rotation matrix to a normalized wxyz value."""

    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray(
            [
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ]
        )
    else:
        axis = int(np.argmax(np.diag(rotation)))
        if axis == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            quaternion = np.asarray(
                [
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                ]
            )
        elif axis == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            quaternion = np.asarray(
                [
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                ]
            )
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            quaternion = np.asarray(
                [
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    return quaternion / np.linalg.norm(quaternion)


def _average_quaternion(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    aligned = right if float(left @ right) >= 0.0 else -right
    value = left + aligned
    norm = float(np.linalg.norm(value))
    if norm < 1e-12:
        return left
    return value / norm


def _motion_scale(value: float, warning: float, block: float) -> float:
    if value <= warning:
        return 1.0
    if value >= block:
        return 0.0
    normalized = (block - value) / (block - warning)
    return normalized * normalized * (3.0 - 2.0 * normalized)


class VirtualObjectFusion:
    """Capture and fuse two controller-derived virtual-object estimates."""

    def __init__(
        self,
        config: VirtualObjectFusionConfig = VirtualObjectFusionConfig(),
        *,
        advisory_closure: bool = False,
    ) -> None:
        if not isinstance(config, VirtualObjectFusionConfig):
            raise ValueError("config must be a VirtualObjectFusionConfig")
        self.config = config
        if type(advisory_closure) is not bool:
            raise ValueError("advisory_closure must be bool")
        self.advisory_closure = advisory_closure
        self.record: VirtualObjectLock | None = None
        self._session_counter = 0
        self._last_sequence: int | None = None
        self._last_pose: Pose | None = None
        self._last_delta: Pose | None = None

    @staticmethod
    def _controllers_in_chest(sample: VrControllerSample) -> HandPoses:
        return HandPoses(
            relative_pose(sample.poses.torso, sample.poses.left),
            relative_pose(sample.poses.torso, sample.poses.right),
        )

    @staticmethod
    def _pair_frame(controllers: HandPoses) -> Pose:
        baseline = controllers.left.position - controllers.right.position
        separation = float(np.linalg.norm(baseline))
        if separation < 1e-6:
            raise ValueError("degenerate_controller_baseline")
        lateral = baseline / separation
        left_fingers = rotate_vector(controllers.left.wxyz, [0.0, 0.0, 1.0])
        right_fingers = rotate_vector(controllers.right.wxyz, [0.0, 0.0, 1.0])
        upward = left_fingers + right_fingers
        upward -= lateral * float(upward @ lateral)
        upward_norm = float(np.linalg.norm(upward))
        if upward_norm < 1e-6:
            raise ValueError("degenerate_controller_orientation")
        upward /= upward_norm
        forward = np.cross(lateral, upward)
        forward_norm = float(np.linalg.norm(forward))
        if forward_norm < 1e-6:
            raise ValueError("degenerate_controller_orientation")
        forward /= forward_norm
        upward = np.cross(forward, lateral)
        rotation = np.column_stack((forward, lateral, upward))
        return Pose(
            0.5 * (controllers.left.position + controllers.right.position),
            _quaternion_from_matrix(rotation),
        )

    def capture(self, sample: VrControllerSample) -> VirtualObjectLock:
        if not isinstance(sample, VrControllerSample):
            raise ValueError("sample must be a VrControllerSample")
        if not sample.valid:
            raise ValueError("invalid_vr_sample")
        controllers = self._controllers_in_chest(sample)
        virtual_object = self._pair_frame(controllers)
        self._session_counter += 1
        self.record = VirtualObjectLock(
            session_id=self._session_counter,
            source_session_id=sample.session_id,
            source_sequence=sample.sequence,
            chest_virtual_object=virtual_object,
            virtual_object_controllers=HandPoses(
                relative_pose(virtual_object, controllers.left),
                relative_pose(virtual_object, controllers.right),
            ),
        )
        self._last_sequence = sample.sequence
        self._last_pose = virtual_object
        self._last_delta = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        return self.record

    def _retained(
        self,
        reasons: tuple[str, ...],
        *,
        closure: OperatorClosureError | None = None,
    ) -> VirtualObjectFusionResult:
        if self._last_pose is None or self._last_delta is None:
            raise ValueError("virtual_object_not_locked")
        return VirtualObjectFusionResult(
            pose=self._last_pose,
            delta=self._last_delta,
            success=False,
            reasons=reasons,
            motion_scale=0.0,
            closure=closure or OperatorClosureError(0.0, 0.0),
        )

    def fuse(self, sample: VrControllerSample) -> VirtualObjectFusionResult:
        if not isinstance(sample, VrControllerSample):
            raise ValueError("sample must be a VrControllerSample")
        if self.record is None:
            raise ValueError("virtual_object_not_locked")
        if not sample.valid:
            return self._retained(("invalid_vr_sample",))
        if sample.session_id != self.record.source_session_id:
            return self._retained(("vr_session_changed",))
        if self._last_sequence is None or sample.sequence <= self._last_sequence:
            return self._retained(("vr_sequence_not_progressing",))
        self._last_sequence = sample.sequence
        controllers = self._controllers_in_chest(sample)
        left_object = compose_pose(
            controllers.left,
            inverse_pose(self.record.virtual_object_controllers.left),
        )
        right_object = compose_pose(
            controllers.right,
            inverse_pose(self.record.virtual_object_controllers.right),
        )
        closure = OperatorClosureError(
            position_m=float(
                np.linalg.norm(left_object.position - right_object.position)
            ),
            orientation_rad=quaternion_angle(
                left_object.wxyz, right_object.wxyz
            ),
        )
        reasons: list[str] = []
        if closure.position_m >= self.config.block_position_m:
            reasons.append("operator_closure_position")
        if closure.orientation_rad >= self.config.block_orientation_rad:
            reasons.append("operator_closure_orientation")
        if reasons and not self.advisory_closure:
            return self._retained(tuple(reasons), closure=closure)

        raw_pose = Pose(
            0.5 * (left_object.position + right_object.position),
            _average_quaternion(left_object.wxyz, right_object.wxyz),
        )
        warnings: list[str] = []
        if self.advisory_closure:
            if closure.position_m >= self.config.warning_position_m:
                warnings.append("operator_closure_position")
            if closure.orientation_rad >= self.config.warning_orientation_rad:
                warnings.append("operator_closure_orientation")
            scale = 1.0
        else:
            scale = min(
                _motion_scale(
                    closure.position_m,
                    self.config.warning_position_m,
                    self.config.block_position_m,
                ),
                _motion_scale(
                    closure.orientation_rad,
                    self.config.warning_orientation_rad,
                    self.config.block_orientation_rad,
                ),
            )
        assert self._last_pose is not None
        pose = Pose(
            self._last_pose.position
            + scale * (raw_pose.position - self._last_pose.position),
            slerp_wxyz(self._last_pose.wxyz, raw_pose.wxyz, scale),
        )
        delta = relative_pose(self.record.chest_virtual_object, pose)
        self._last_pose = pose
        self._last_delta = delta
        return VirtualObjectFusionResult(
            pose=pose,
            delta=delta,
            success=True,
            reasons=(),
            motion_scale=scale,
            closure=closure,
            warnings=tuple(warnings),
        )

    def unlock(self) -> None:
        self.record = None
        self._last_sequence = None
        self._last_pose = None
        self._last_delta = None
