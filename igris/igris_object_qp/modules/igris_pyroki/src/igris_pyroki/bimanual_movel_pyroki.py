"""PyRoki kinematics adapter for the command-free bimanual MoveL core.

The adapter exposes 14-arm-joint linearizations in the pelvis/base frame used
by :class:`igris_pyroki.solver.BimanualIK`.  Hand twists are ordered
``[linear_xyz, angular_xyz]``.  The angular block is a *spatial* angular
velocity: a quaternion derivative ``q_dot`` in ``wxyz`` convention is mapped
as ``omega = 2 * vector(q_dot * conjugate(q))``.

All active PyRoki self-collision pairs are returned without filtering.  Each
distance row has a stable label derived from the active sphere indices, the
collision model's ``_geom_to_link_idx`` mapping, and ``link_names``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from igris_pyroki.solver import BimanualIK


ARM_DOF = 14


def _finite_vector(value: object, size: int, name: str) -> np.ndarray:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return result


def _readonly(value: np.ndarray) -> np.ndarray:
    value.setflags(write=False)
    return value


def _quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


def spatial_rotation_error(
    target_wxyz: Sequence[float], current_wxyz: Sequence[float]
) -> np.ndarray:
    """Return ``Log(R_target R_current^-1)`` as a base-frame rotation vector."""

    target = _finite_vector(target_wxyz, 4, "target_wxyz")
    current = _finite_vector(current_wxyz, 4, "current_wxyz")
    for name, quaternion in (("target_wxyz", target), ("current_wxyz", current)):
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1.0e-12:
            raise ValueError(f"{name} must have nonzero norm")
        quaternion /= norm
    relative = _quaternion_multiply(target, current * np.asarray([1.0, -1.0, -1.0, -1.0]))
    if relative[0] < 0.0:
        relative = -relative
    vector_norm = float(np.linalg.norm(relative[1:]))
    if vector_norm <= 1.0e-12:
        return 2.0 * relative[1:]
    angle = 2.0 * math.atan2(vector_norm, float(relative[0]))
    return angle * relative[1:] / vector_norm


def _spatial_angular_jacobian(
    quaternion: np.ndarray, quaternion_jacobian: np.ndarray
) -> np.ndarray:
    """Map a ``wxyz`` quaternion Jacobian to base-frame angular velocity."""

    scalar = float(quaternion[0])
    vector = quaternion[1:]
    scalar_derivative = quaternion_jacobian[0]
    vector_derivative = quaternion_jacobian[1:]
    cross = np.cross(vector[:, None], vector_derivative, axisa=0, axisb=0, axisc=0)
    return 2.0 * (
        scalar * vector_derivative
        - vector[:, None] * scalar_derivative[None, :]
        + cross
    )


@dataclass(frozen=True)
class BimanualMoveLLinearization:
    """One finite kinematic and self-collision linearization."""

    hands_wxyz_xyz: np.ndarray
    left_jacobian: np.ndarray
    right_jacobian: np.ndarray
    distances: np.ndarray
    distance_gradients: np.ndarray
    pair_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        arrays = {
            "hands_wxyz_xyz": ((2, 7), self.hands_wxyz_xyz),
            "left_jacobian": ((6, ARM_DOF), self.left_jacobian),
            "right_jacobian": ((6, ARM_DOF), self.right_jacobian),
        }
        converted: dict[str, np.ndarray] = {}
        for name, (shape, value) in arrays.items():
            result = np.array(value, dtype=np.float64, copy=True)
            if result.shape != shape or not np.isfinite(result).all():
                raise ValueError(f"{name} must have finite shape {shape}")
            converted[name] = _readonly(result)
        distances = np.array(self.distances, dtype=np.float64, copy=True)
        gradients = np.array(self.distance_gradients, dtype=np.float64, copy=True)
        labels = tuple(self.pair_labels)
        if distances.ndim != 1 or not np.isfinite(distances).all():
            raise ValueError("distances must be a finite vector")
        if gradients.shape != (distances.size, ARM_DOF) or not np.isfinite(gradients).all():
            raise ValueError("distance_gradients must have shape (distance_count, 14)")
        if len(labels) != distances.size or len(set(labels)) != len(labels):
            raise ValueError("pair_labels must uniquely label every distance row")
        for name, value in converted.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "distances", _readonly(distances))
        object.__setattr__(self, "distance_gradients", _readonly(gradients))
        object.__setattr__(self, "pair_labels", labels)

    @property
    def left_wxyz_xyz(self) -> np.ndarray:
        return self.hands_wxyz_xyz[0]

    @property
    def right_wxyz_xyz(self) -> np.ndarray:
        return self.hands_wxyz_xyz[1]


class BimanualMoveLPyroki:
    """JIT-backed CPU-compatible FK/Jacobian/collision adapter."""

    def __init__(
        self,
        ik: BimanualIK | None = None,
        *,
        hand_q: Sequence[float] | None = None,
    ) -> None:
        self.ik = BimanualIK() if ik is None else ik
        if not isinstance(self.ik, BimanualIK):
            raise ValueError("ik must be BimanualIK")
        self.hand_q = (
            None
            if hand_q is None
            else _readonly(_finite_vector(hand_q, 8, "hand_q"))
        )
        self._arm_indices = np.asarray(self.ik._arm_pyroki_indices, dtype=np.int32)
        self._target_indices = np.asarray(self.ik._target_indices, dtype=np.int32)
        self.pair_labels = self._make_pair_labels()

        robot = self.ik.robot
        collision = self.ik.collision
        arm_indices = jnp.asarray(self._arm_indices)
        target_indices = jnp.asarray(self._target_indices)

        def hands_from_pyroki(q_pyroki: jax.Array) -> jax.Array:
            return robot.forward_kinematics(q_pyroki)[target_indices]

        def values(q_template: jax.Array, q_arm: jax.Array):
            q_pyroki = q_template.at[arm_indices].set(q_arm)
            hands = robot.forward_kinematics(q_pyroki)[target_indices]
            distances = collision.compute_self_collision_distance(robot, q_pyroki)
            return hands, distances

        def linearize(q_template: jax.Array, q_arm: jax.Array):
            value = values(q_template, q_arm)
            jacobian = jax.jacfwd(values, argnums=1)(q_template, q_arm)
            return value, jacobian

        self._hands_jit = jax.jit(hands_from_pyroki)
        self._batch_hands_jit = jax.jit(jax.vmap(hands_from_pyroki))
        self._linearize_jit = jax.jit(linearize)

    def _make_pair_labels(self) -> tuple[str, ...]:
        collision = self.ik.collision
        geometry_links = np.asarray(collision._geom_to_link_idx, dtype=np.int32)
        labels = []
        for sphere_i, sphere_j in zip(
            collision.active_idx_i, collision.active_idx_j, strict=True
        ):
            link_i = collision.link_names[int(geometry_links[int(sphere_i)])]
            link_j = collision.link_names[int(geometry_links[int(sphere_j)])]
            labels.append(
                f"sphere[{int(sphere_i)}]:{link_i}<->sphere[{int(sphere_j)}]:{link_j}"
            )
        if len(labels) != len(set(labels)):
            raise ValueError("active collision pair labels are not unique")
        return tuple(labels)

    def _to_pyroki(self, q_sdk: Sequence[float]) -> np.ndarray:
        return np.asarray(
            self.ik.mapping.sdk_to_pyroki(q_sdk, hand_q=self.hand_q),
            dtype=np.float64,
        )

    def to_pyroki(self, q_sdk: Sequence[float]) -> np.ndarray:
        """Return the configured full PyRoki pose, including fixed hand joints."""

        return _readonly(np.array(self._to_pyroki(q_sdk), copy=True))

    def hand_poses(self, q_sdk: Sequence[float]) -> np.ndarray:
        """Return two ``[wxyz, xyz]`` hand poses in the pelvis/base frame."""

        hands = np.asarray(self._hands_jit(jnp.asarray(self._to_pyroki(q_sdk))))
        if hands.shape != (2, 7) or not np.isfinite(hands).all():
            raise ValueError("PyRoki returned invalid hand poses")
        return _readonly(np.array(hands, dtype=np.float64, copy=True))

    def batch_hand_poses(self, q_sdk: Sequence[Sequence[float]]) -> np.ndarray:
        """Vectorized source-target FK for an ``(frames, 31)`` SDK array."""

        values = np.array(q_sdk, dtype=np.float64, copy=True)
        if values.ndim != 2 or values.shape[1] != 31 or not np.isfinite(values).all():
            raise ValueError("q_sdk must have finite shape (frames, 31)")
        q_pyroki = np.stack([self._to_pyroki(row) for row in values])
        hands = np.asarray(self._batch_hands_jit(jnp.asarray(q_pyroki)))
        if hands.shape != (values.shape[0], 2, 7) or not np.isfinite(hands).all():
            raise ValueError("PyRoki returned invalid batched hand poses")
        return _readonly(np.array(hands, dtype=np.float64, copy=True))

    def linearize(self, q_sdk: Sequence[float]) -> BimanualMoveLLinearization:
        """Return hand spatial Jacobians and every active collision row."""

        q_pyroki = self._to_pyroki(q_sdk)
        q_arm = q_pyroki[self._arm_indices]
        (hands, distances), (hand_derivatives, distance_gradients) = (
            self._linearize_jit(jnp.asarray(q_pyroki), jnp.asarray(q_arm))
        )
        hands_np = np.asarray(hands, dtype=np.float64)
        hand_derivatives_np = np.asarray(hand_derivatives, dtype=np.float64)
        spatial_jacobians = []
        for hand in range(2):
            linear = hand_derivatives_np[hand, 4:, :]
            angular = _spatial_angular_jacobian(
                hands_np[hand, :4], hand_derivatives_np[hand, :4, :]
            )
            spatial_jacobians.append(np.vstack((linear, angular)))
        return BimanualMoveLLinearization(
            hands_wxyz_xyz=hands_np,
            left_jacobian=spatial_jacobians[0],
            right_jacobian=spatial_jacobians[1],
            distances=np.asarray(distances),
            distance_gradients=np.asarray(distance_gradients),
            pair_labels=self.pair_labels,
        )

    def warmup(self, q_sdk: Sequence[float]) -> None:
        """Compile both batch-independent kernels on the caller-selected backend."""

        self.hand_poses(q_sdk)
        self.linearize(q_sdk)


__all__ = [
    "ARM_DOF",
    "BimanualMoveLLinearization",
    "BimanualMoveLPyroki",
    "spatial_rotation_error",
]
