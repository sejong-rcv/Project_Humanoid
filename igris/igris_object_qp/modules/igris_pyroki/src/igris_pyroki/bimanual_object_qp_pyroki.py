"""Pure-NumPy bridge from PyRoki MoveL data to object-QP relations.

The caller supplies all state.  Poses use ``wxyz_xyz`` and ``T_A_B`` means
the pose of B expressed in A.  Every twist is spatial and ordered
``[linear_xyz, angular_xyz]`` in pelvis/base axes.  This module performs no
optimization, limit construction, collision filtering, or trajectory update.

For attachment i, the returned relation is::

    J_i qdot ~= M_i V_O + c_i

where ``V_O`` is the spatial twist of the object-frame origin,
``M_i = [[I, -skew(r_i)], [0, I]]``, and
``r_i = p_W_Hdesired - p_W_O``.  Thus its linear block is
``v_O + omega_O cross r_i``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Sequence

import numpy as np

from igris_pyroki.bimanual_movel_pyroki import (
    ARM_DOF,
    BimanualMoveLLinearization,
    spatial_rotation_error,
)
from igris_pyroki.bimanual_virtual_object import (
    compose_pose_wxyz_xyz,
    normalize_hands_wxyz_xyz,
    normalize_pose_wxyz_xyz,
)


def _readonly_copy(value: object) -> np.ndarray:
    copied = np.array(value, dtype=np.float64, copy=True)
    copied.setflags(write=False)
    return copied


def _finite_array(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must have finite shape {shape}") from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must have finite shape {shape}")
    return result


def _finite_nonnegative_gain(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative scalar")
    gain = float(value)
    if not math.isfinite(gain) or gain < 0.0:
        raise ValueError(f"{name} must be a finite non-negative scalar")
    return gain


def spatial_object_twist_map(r: Sequence[float]) -> np.ndarray:
    """Return the 6x6 map from object-origin twist to an offset point twist."""

    offset = _finite_array(r, (3,), "r")
    rx, ry, rz = offset
    skew = np.asarray(
        [[0.0, -rz, ry], [rz, 0.0, -rx], [-ry, rx, 0.0]],
        dtype=np.float64,
    )
    result = np.block(
        [[np.eye(3), -skew], [np.zeros((3, 3)), np.eye(3)]]
    )
    return _readonly_copy(result)


@dataclass(frozen=True)
class BimanualObjectRelationLinearization:
    """One immutable object/hand relation plus unchanged collision rows."""

    current_hands_wxyz_xyz: np.ndarray
    desired_hands_wxyz_xyz: np.ndarray
    left_jacobian: np.ndarray
    right_jacobian: np.ndarray
    left_object_map: np.ndarray
    right_object_map: np.ndarray
    left_relation_offset: np.ndarray
    right_relation_offset: np.ndarray
    distances: np.ndarray
    distance_gradients: np.ndarray
    pair_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        current = normalize_hands_wxyz_xyz(
            self.current_hands_wxyz_xyz, name="current_hands_wxyz_xyz"
        )
        desired = normalize_hands_wxyz_xyz(
            self.desired_hands_wxyz_xyz, name="desired_hands_wxyz_xyz"
        )
        fixed_shapes = {
            "left_jacobian": ((6, ARM_DOF), self.left_jacobian),
            "right_jacobian": ((6, ARM_DOF), self.right_jacobian),
            "left_object_map": ((6, 6), self.left_object_map),
            "right_object_map": ((6, 6), self.right_object_map),
            "left_relation_offset": ((6,), self.left_relation_offset),
            "right_relation_offset": ((6,), self.right_relation_offset),
        }
        converted = {
            name: _finite_array(value, shape, name)
            for name, (shape, value) in fixed_shapes.items()
        }
        try:
            distances = np.array(self.distances, dtype=np.float64, copy=True)
            gradients = np.array(
                self.distance_gradients, dtype=np.float64, copy=True
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("collision rows must be finite arrays") from exc
        if distances.ndim != 1 or not np.isfinite(distances).all():
            raise ValueError("distances must be a finite vector")
        if (
            gradients.shape != (distances.size, ARM_DOF)
            or not np.isfinite(gradients).all()
        ):
            raise ValueError(
                "distance_gradients must have shape (distance_count, 14)"
            )
        labels = tuple(self.pair_labels)
        if len(labels) != distances.size or len(set(labels)) != len(labels):
            raise ValueError("pair_labels must uniquely label every distance row")

        object.__setattr__(self, "current_hands_wxyz_xyz", _readonly_copy(current))
        object.__setattr__(self, "desired_hands_wxyz_xyz", _readonly_copy(desired))
        for name, value in converted.items():
            object.__setattr__(self, name, _readonly_copy(value))
        object.__setattr__(self, "distances", _readonly_copy(distances))
        object.__setattr__(self, "distance_gradients", _readonly_copy(gradients))
        object.__setattr__(self, "pair_labels", labels)

    @property
    def current_left_wxyz_xyz(self) -> np.ndarray:
        return self.current_hands_wxyz_xyz[0]

    @property
    def current_right_wxyz_xyz(self) -> np.ndarray:
        return self.current_hands_wxyz_xyz[1]

    @property
    def desired_left_wxyz_xyz(self) -> np.ndarray:
        return self.desired_hands_wxyz_xyz[0]

    @property
    def desired_right_wxyz_xyz(self) -> np.ndarray:
        return self.desired_hands_wxyz_xyz[1]


def linearize_bimanual_object_relations(
    linearization: BimanualMoveLLinearization,
    T_W_O: Sequence[float],
    attachments_O_left_right: object,
    translation_gain: float,
    rotation_gain: float,
) -> BimanualObjectRelationLinearization:
    """Build object-QP hand relations without invoking the numerical solver."""

    if not isinstance(linearization, BimanualMoveLLinearization):
        raise TypeError("linearization must be BimanualMoveLLinearization")
    object_pose = normalize_pose_wxyz_xyz(T_W_O, name="T_W_O")
    attachments = normalize_hands_wxyz_xyz(
        attachments_O_left_right, name="attachments_O_left_right"
    )
    translation = _finite_nonnegative_gain(translation_gain, "translation_gain")
    rotation = _finite_nonnegative_gain(rotation_gain, "rotation_gain")
    current_hands = normalize_hands_wxyz_xyz(
        linearization.hands_wxyz_xyz, name="current_hands_wxyz_xyz"
    )
    desired_hands = np.stack(
        [
            compose_pose_wxyz_xyz(object_pose, attachment)
            for attachment in attachments
        ]
    )

    maps: list[np.ndarray] = []
    offsets: list[np.ndarray] = []
    for current, desired in zip(current_hands, desired_hands, strict=True):
        maps.append(spatial_object_twist_map(desired[4:] - object_pose[4:]))
        offsets.append(
            np.concatenate(
                (
                    translation * (desired[4:] - current[4:]),
                    rotation * spatial_rotation_error(desired[:4], current[:4]),
                )
            )
        )

    return BimanualObjectRelationLinearization(
        current_hands_wxyz_xyz=current_hands,
        desired_hands_wxyz_xyz=desired_hands,
        left_jacobian=linearization.left_jacobian,
        right_jacobian=linearization.right_jacobian,
        left_object_map=maps[0],
        right_object_map=maps[1],
        left_relation_offset=offsets[0],
        right_relation_offset=offsets[1],
        distances=linearization.distances,
        distance_gradients=linearization.distance_gradients,
        pair_labels=linearization.pair_labels,
    )


__all__ = [
    "BimanualObjectRelationLinearization",
    "linearize_bimanual_object_relations",
    "spatial_object_twist_map",
]
