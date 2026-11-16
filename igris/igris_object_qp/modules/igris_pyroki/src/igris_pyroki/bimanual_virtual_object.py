"""Pure-NumPy virtual-object target generation for bimanual MoveL.

All poses use ``wxyz_xyz`` and the explicit convention ``T_A_B``: the pose of
frame B expressed in frame A.  Composition follows
``T_W_B = T_W_A @ T_A_B``.  This module performs no frame conversion,
kinematics, optimization, I/O, or external activity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np


class VirtualObjectMode(str, Enum):
    FREE = "FREE"
    CAPTURE = "CAPTURE"
    CAPTURED = "CAPTURED"
    HOLD = "HOLD"


def _unit_grasp_axis(grasp_axis: int | Sequence[float]) -> np.ndarray:
    if isinstance(grasp_axis, (int, np.integer)) and not isinstance(grasp_axis, bool):
        index = int(grasp_axis)
        if index not in (0, 1, 2):
            raise ValueError("grasp_axis index must be 0, 1, or 2")
        axis = np.zeros(3, dtype=np.float64)
        axis[index] = 1.0
        return axis
    try:
        axis = np.asarray(grasp_axis, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("grasp_axis must be an axis index or finite unit vector") from exc
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError("grasp_axis must be an axis index or finite unit vector")
    norm = float(np.linalg.norm(axis))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("grasp_axis vector must be unit length")
    return axis.copy()


def side_grasp_attachments(
    width_m: float,
    grasp_axis: int | Sequence[float],
    left_wxyz: Sequence[float],
    right_wxyz: Sequence[float],
    clearance_m: float = 0.0,
) -> np.ndarray:
    """Return explicit object-frame left/right side-grasp palm transforms.

    Left is placed on the positive grasp axis and right on the negative axis.
    Their literal center separation is ``width_m + 2 * clearance_m`` and the
    midpoint is the object origin.  Orientations are caller-supplied; no robot
    convention or cuRobo geometry is inferred here.
    """

    width = float(width_m)
    clearance = float(clearance_m)
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("width_m must be finite and positive")
    if not math.isfinite(clearance) or clearance < 0.0:
        raise ValueError("clearance_m must be finite and non-negative")
    axis = _unit_grasp_axis(grasp_axis)
    left_quaternion = normalize_pose_wxyz_xyz(
        [*left_wxyz, 0.0, 0.0, 0.0], name="left_wxyz"
    )[:4]
    right_quaternion = normalize_pose_wxyz_xyz(
        [*right_wxyz, 0.0, 0.0, 0.0], name="right_wxyz"
    )[:4]
    half_gap = 0.5 * (width + 2.0 * clearance)
    return np.stack(
        (
            np.concatenate((left_quaternion, half_gap * axis)),
            np.concatenate((right_quaternion, -half_gap * axis)),
        )
    )


@dataclass(frozen=True)
class SideGraspConfig:
    width_m: float
    grasp_axis: int | Sequence[float]
    left_wxyz: Sequence[float]
    right_wxyz: Sequence[float]
    clearance_m: float = 0.0

    def __post_init__(self) -> None:
        attachments = side_grasp_attachments(
            self.width_m,
            self.grasp_axis,
            self.left_wxyz,
            self.right_wxyz,
            self.clearance_m,
        )
        object.__setattr__(self, "width_m", float(self.width_m))
        object.__setattr__(self, "clearance_m", float(self.clearance_m))
        object.__setattr__(self, "grasp_axis", _readonly_copy(_unit_grasp_axis(self.grasp_axis)))
        object.__setattr__(self, "left_wxyz", _readonly_copy(attachments[0, :4]))
        object.__setattr__(self, "right_wxyz", _readonly_copy(attachments[1, :4]))

    @property
    def attachments_O_left_right(self) -> np.ndarray:
        return _readonly_copy(
            side_grasp_attachments(
                self.width_m,
                self.grasp_axis,
                self.left_wxyz,
                self.right_wxyz,
                self.clearance_m,
            )
        )


def _readonly_copy(value: np.ndarray) -> np.ndarray:
    copied = np.array(value, dtype=np.float64, copy=True)
    copied.setflags(write=False)
    return copied


def normalize_pose_wxyz_xyz(pose: Sequence[float], *, name: str = "pose") -> np.ndarray:
    """Validate a finite pose and normalize its nonzero wxyz quaternion."""

    try:
        value = np.asarray(pose, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite wxyz_xyz pose") from exc
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite wxyz_xyz pose with shape (7,)")
    norm = float(np.linalg.norm(value[:4]))
    if norm <= 1.0e-12:
        raise ValueError(f"{name} quaternion must be nonzero")
    result = value.copy()
    result[:4] /= norm
    significant = np.flatnonzero(np.abs(result[:4]) > 1.0e-12)
    if significant.size and result[int(significant[0])] < 0.0:
        result[:4] *= -1.0
    return result


def normalize_hands_wxyz_xyz(hands: object, *, name: str = "hands") -> np.ndarray:
    try:
        value = np.asarray(hands, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain two finite wxyz_xyz poses") from exc
    if value.shape != (2, 7):
        raise ValueError(f"{name} must have shape (2, 7), ordered left then right")
    return np.stack(
        (
            normalize_pose_wxyz_xyz(value[0], name=f"{name}[left]"),
            normalize_pose_wxyz_xyz(value[1], name=f"{name}[right]"),
        )
    )


def quaternion_multiply_wxyz(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    lw, lx, ly, lz = np.asarray(left, dtype=np.float64)
    rw, rx, ry, rz = np.asarray(right, dtype=np.float64)
    return np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


def rotate_vector_wxyz(quaternion: Sequence[float], vector: Sequence[float]) -> np.ndarray:
    q = normalize_pose_wxyz_xyz([*quaternion, 0.0, 0.0, 0.0], name="quaternion")[:4]
    vector_value = np.asarray(vector, dtype=np.float64)
    if vector_value.shape != (3,) or not np.isfinite(vector_value).all():
        raise ValueError("vector must be finite with shape (3,)")
    q_vector = q[1:]
    cross = np.cross(q_vector, vector_value)
    return vector_value + 2.0 * (q[0] * cross + np.cross(q_vector, cross))


def compose_pose_wxyz_xyz(T_A_B: Sequence[float], T_B_C: Sequence[float]) -> np.ndarray:
    """Compose ``T_A_C = T_A_B @ T_B_C`` under the documented convention."""

    left = normalize_pose_wxyz_xyz(T_A_B, name="T_A_B")
    right = normalize_pose_wxyz_xyz(T_B_C, name="T_B_C")
    quaternion = quaternion_multiply_wxyz(left[:4], right[:4])
    translation = left[4:] + rotate_vector_wxyz(left[:4], right[4:])
    result = normalize_pose_wxyz_xyz(np.concatenate((quaternion, translation)))
    if result[:4] @ left[:4] < 0.0:
        result[:4] *= -1.0
    return result


def invert_pose_wxyz_xyz(T_A_B: Sequence[float]) -> np.ndarray:
    """Return ``T_B_A = inv(T_A_B)``."""

    pose = normalize_pose_wxyz_xyz(T_A_B, name="T_A_B")
    inverse_quaternion = pose[:4] * np.asarray([1.0, -1.0, -1.0, -1.0])
    inverse_translation = -rotate_vector_wxyz(inverse_quaternion, pose[4:])
    return normalize_pose_wxyz_xyz(np.concatenate((inverse_quaternion, inverse_translation)))


def pose_residual(pose: Sequence[float], reference: Sequence[float]) -> np.ndarray:
    """Return ``[translation_norm_m, shortest_rotation_angle_rad]``."""

    current = normalize_pose_wxyz_xyz(pose, name="pose")
    desired = normalize_pose_wxyz_xyz(reference, name="reference")
    translation = float(np.linalg.norm(current[4:] - desired[4:]))
    dot = float(np.clip(abs(current[:4] @ desired[:4]), 0.0, 1.0))
    return np.asarray([translation, 2.0 * math.acos(dot)], dtype=np.float64)


@dataclass(frozen=True)
class GaugeRebaseResult:
    T_W_O: np.ndarray
    attachments_O_left_right: np.ndarray
    G_Oold_Onew: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "T_W_O",
            _readonly_copy(normalize_pose_wxyz_xyz(self.T_W_O, name="T_W_O")),
        )
        object.__setattr__(
            self,
            "attachments_O_left_right",
            _readonly_copy(
                normalize_hands_wxyz_xyz(
                    self.attachments_O_left_right,
                    name="attachments_O_left_right",
                )
            ),
        )
        object.__setattr__(
            self,
            "G_Oold_Onew",
            _readonly_copy(
                normalize_pose_wxyz_xyz(self.G_Oold_Onew, name="G_Oold_Onew")
            ),
        )


def rebase_captured_virtual_object(
    T_W_O_old: Sequence[float],
    attachments_Oold_left_right: object,
    old_T_right_object: Sequence[float],
    new_T_right_object: Sequence[float],
) -> GaugeRebaseResult:
    """Gauge-rebase a capture without changing either world hand target.

    ``G = inv(old_T_R_O) @ new_T_R_O`` is ``T_Oold_Onew``.  The equivalent
    representation is ``T_W_Onew = T_W_Oold @ G`` and
    ``T_Onew_hand = inv(G) @ T_Oold_hand``.
    """

    object_old = normalize_pose_wxyz_xyz(T_W_O_old, name="T_W_O_old")
    attachments_old = normalize_hands_wxyz_xyz(
        attachments_Oold_left_right, name="attachments_Oold_left_right"
    )
    old_right_object = normalize_pose_wxyz_xyz(
        old_T_right_object, name="old_T_right_object"
    )
    new_right_object = normalize_pose_wxyz_xyz(
        new_T_right_object, name="new_T_right_object"
    )
    gauge = compose_pose_wxyz_xyz(
        invert_pose_wxyz_xyz(old_right_object), new_right_object
    )
    inverse_gauge = invert_pose_wxyz_xyz(gauge)
    object_new = compose_pose_wxyz_xyz(object_old, gauge)
    attachments_new = np.stack(
        tuple(
            compose_pose_wxyz_xyz(inverse_gauge, attachment)
            for attachment in attachments_old
        )
    )
    return GaugeRebaseResult(object_new, attachments_new, gauge)


@dataclass(frozen=True)
class VirtualObjectOutput:
    targets_wxyz_xyz: np.ndarray
    mode: VirtualObjectMode
    captured: bool
    capture_occurred: bool
    T_W_O: np.ndarray | None
    attachments_O_left_right: np.ndarray | None

    def __post_init__(self) -> None:
        targets = normalize_hands_wxyz_xyz(self.targets_wxyz_xyz, name="targets_wxyz_xyz")
        object_pose = (
            None
            if self.T_W_O is None
            else normalize_pose_wxyz_xyz(self.T_W_O, name="T_W_O")
        )
        attachments = self.attachments_O_left_right
        if attachments is not None:
            attachments = normalize_hands_wxyz_xyz(
                attachments, name="attachments_O_left_right"
            )
        object.__setattr__(self, "targets_wxyz_xyz", _readonly_copy(targets))
        object.__setattr__(self, "T_W_O", None if object_pose is None else _readonly_copy(object_pose))
        object.__setattr__(
            self,
            "attachments_O_left_right",
            None if attachments is None else _readonly_copy(attachments),
        )


class BimanualVirtualObject:
    """Stateful capture/HOLD target generator with immutable attachments."""

    def __init__(
        self,
        T_right_object: Sequence[float],
        *,
        side_grasp: SideGraspConfig | None = None,
    ) -> None:
        self.T_right_object = _readonly_copy(
            normalize_pose_wxyz_xyz(T_right_object, name="T_right_object")
        )
        if side_grasp is not None and not isinstance(side_grasp, SideGraspConfig):
            raise ValueError("side_grasp must be SideGraspConfig or None")
        self._side_grasp_config = side_grasp
        self.reset()

    @property
    def captured(self) -> bool:
        return self._attachments is not None

    @property
    def attachments_O_left_right(self) -> np.ndarray | None:
        return None if self._attachments is None else _readonly_copy(self._attachments)

    @property
    def captured_side_grasp_width_m(self) -> float | None:
        return (
            None
            if self._captured_side_grasp is None
            else self._captured_side_grasp.width_m
        )

    def configure_side_grasp(self, config: SideGraspConfig) -> None:
        if self.captured:
            raise ValueError("side grasp cannot be reconfigured while captured")
        if not isinstance(config, SideGraspConfig):
            raise ValueError("config must be SideGraspConfig")
        self._side_grasp_config = config

    def reset(self) -> None:
        self._attachments: np.ndarray | None = None
        self._captured_side_grasp: SideGraspConfig | None = None
        self._last_targets: np.ndarray | None = None
        self._last_object_pose: np.ndarray | None = None

    def update(
        self,
        conditioned_hands_wxyz_xyz: object,
        mode: VirtualObjectMode | str,
        *,
        valid: bool = True,
    ) -> VirtualObjectOutput:
        try:
            requested = VirtualObjectMode(mode)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported virtual-object mode: {mode!r}") from exc
        if not isinstance(valid, (bool, np.bool_)):
            raise ValueError("valid must be boolean")

        if not valid or requested is VirtualObjectMode.HOLD:
            if self._last_targets is None:
                raise ValueError("HOLD requires a previous valid target")
            return self._output(self._last_targets, VirtualObjectMode.HOLD, False)

        hands = normalize_hands_wxyz_xyz(conditioned_hands_wxyz_xyz)

        if requested is VirtualObjectMode.FREE:
            self._last_targets = hands.copy()
            return self._output(hands, VirtualObjectMode.FREE, False)

        capture_occurred = False
        if requested is VirtualObjectMode.CAPTURE and not self.captured:
            T_W_L, T_W_R = hands
            if self._side_grasp_config is None:
                T_W_O = compose_pose_wxyz_xyz(T_W_R, self.T_right_object)
                T_O_W = invert_pose_wxyz_xyz(T_W_O)
                attachments = np.stack(
                    (
                        compose_pose_wxyz_xyz(T_O_W, T_W_L),
                        compose_pose_wxyz_xyz(T_O_W, T_W_R),
                    )
                )
                captured_side_grasp = None
            else:
                attachments = self._side_grasp_config.attachments_O_left_right
                T_W_O = compose_pose_wxyz_xyz(
                    T_W_R, invert_pose_wxyz_xyz(attachments[1])
                )
                captured_side_grasp = self._side_grasp_config
            self._attachments = attachments.copy()
            self._captured_side_grasp = captured_side_grasp
            capture_occurred = True
        elif not self.captured:
            raise ValueError("CAPTURED mode requires a prior CAPTURE")

        assert self._attachments is not None
        T_R_O = (
            self.T_right_object
            if self._captured_side_grasp is None
            else invert_pose_wxyz_xyz(self._attachments[1])
        )
        T_W_O_goal = compose_pose_wxyz_xyz(hands[1], T_R_O)
        targets = np.stack(
            (
                compose_pose_wxyz_xyz(T_W_O_goal, self._attachments[0]),
                compose_pose_wxyz_xyz(T_W_O_goal, self._attachments[1]),
            )
        )
        self._last_object_pose = T_W_O_goal.copy()
        self._last_targets = targets.copy()
        output_mode = VirtualObjectMode.CAPTURE if capture_occurred else VirtualObjectMode.CAPTURED
        return self._output(targets, output_mode, capture_occurred)

    def _output(
        self,
        targets: np.ndarray,
        mode: VirtualObjectMode,
        capture_occurred: bool,
    ) -> VirtualObjectOutput:
        return VirtualObjectOutput(
            targets,
            mode,
            self.captured,
            capture_occurred,
            self._last_object_pose,
            self._attachments,
        )
