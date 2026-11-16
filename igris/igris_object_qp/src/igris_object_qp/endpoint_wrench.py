"""Read-only apparent hand-wrench estimation from measured joint torque.

This module never talks to a robot or a simulator.  The reported wrench solves
``tau_joint = J.T @ wrench``; it is not gravity compensated and must not be
interpreted as an identified contact force or as a torque/safety limit.

PyRoki and JAX are loaded lazily on the first :meth:`estimate` or
:meth:`warmup` call.  That call constructs the kinematic model and compiles a
CPU hand-FK Jacobian, so it is substantially more expensive than later calls.
Callers should set their single-thread numerical environment (for example
``OPENBLAS_NUM_THREADS=1`` and ``OMP_NUM_THREADS=1``) before importing this
module.  ``JAX_PLATFORMS`` defaults to ``cpu`` if the caller did not set it.
"""
from __future__ import annotations

import os
import threading
from typing import Sequence

# Select the permitted backend before the lazy JAX import.  An already-loaded
# non-CPU JAX backend is rejected when the estimator is initialized.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np


SDK_DOF = 31
ARM_STARTS = (15, 22)
REFERENCE_LENGTH_M = 0.1
DAMPING_LAMBDA = 0.01
RANK_RELATIVE_CUTOFF = 1.0e-6
CONDITION_THRESHOLD = 100.0
RELATIVE_RESIDUAL_THRESHOLD = 0.2
_MAX_FINITE_FLOAT = float(np.finfo(np.float64).max)


def _finite_vector(value: object, name: str) -> np.ndarray:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must have finite shape (31,)") from exc
    if result.shape != (SDK_DOF,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must have finite shape (31,)")
    return result


def _rotation_matrix(wxyz: Sequence[float]) -> np.ndarray:
    quaternion = np.asarray(wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if (
        quaternion.shape != (4,)
        or not np.isfinite(quaternion).all()
        or norm <= 1.0e-12
    ):
        raise ValueError("quaternion must contain four finite, nonzero values")
    w, x, y, z = quaternion / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quaternion_multiply(left: Sequence[float], right: Sequence[float]) -> np.ndarray:
    lw, lx, ly, lz = np.asarray(left, dtype=np.float64)
    rw, rx, ry, rz = np.asarray(right, dtype=np.float64)
    result = np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )
    return result / np.linalg.norm(result)


def _skew(vector: Sequence[float]) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _spatial_angular_jacobian(
    quaternion: np.ndarray, quaternion_jacobian: np.ndarray
) -> np.ndarray:
    """Map a wxyz quaternion derivative to base-frame angular velocity."""

    scalar = float(quaternion[0])
    vector = quaternion[1:]
    scalar_derivative = quaternion_jacobian[0]
    vector_derivative = quaternion_jacobian[1:]
    cross = np.cross(
        vector[:, None], vector_derivative, axisa=0, axisb=0, axisc=0
    )
    return 2.0 * (
        scalar * vector_derivative
        - vector[:, None] * scalar_derivative[None, :]
        + cross
    )


def _shift_jacobian_to_tcp(
    root_jacobian: np.ndarray, root_to_tcp_base: np.ndarray
) -> np.ndarray:
    """Shift a ``[linear; spatial-angular]`` Jacobian from root to TCP."""

    jacobian = np.array(root_jacobian, dtype=np.float64, copy=True)
    offset = np.asarray(root_to_tcp_base, dtype=np.float64)
    if jacobian.ndim != 2 or jacobian.shape[0] != 6 or offset.shape != (3,):
        raise ValueError("expected Jacobian shape (6, n) and offset shape (3,)")
    if not np.isfinite(jacobian).all() or not np.isfinite(offset).all():
        raise ValueError("Jacobian and offset must be finite")
    jacobian[:3] -= _skew(offset) @ jacobian[3:]
    return jacobian


def _solve_wrench(
    jacobian: np.ndarray, tau: np.ndarray
) -> tuple[np.ndarray, float, float, bool]:
    """Return a finite scaled damped-SVD wrench and diagnostics."""

    jacobian = np.asarray(jacobian, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    if jacobian.shape != (6, 7) or tau.shape != (7,):
        raise ValueError("expected Jacobian shape (6, 7) and torque shape (7,)")
    if not np.isfinite(jacobian).all() or not np.isfinite(tau).all():
        raise ValueError("Jacobian and torque must be finite")

    # z=[force, moment/reference_length], B and y are dimensionless-scaled.
    scale = np.diag(
        [
            1.0,
            1.0,
            1.0,
            REFERENCE_LENGTH_M,
            REFERENCE_LENGTH_M,
            REFERENCE_LENGTH_M,
        ]
    )
    matrix = jacobian.T @ scale / REFERENCE_LENGTH_M
    target = tau / REFERENCE_LENGTH_M
    u, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    cutoff = largest * RANK_RELATIVE_CUTOFF
    rank = int(np.count_nonzero(singular_values > cutoff)) if largest > 0.0 else 0
    smallest = float(singular_values[-1]) if singular_values.size else 0.0
    condition = largest / smallest if smallest > 0.0 else _MAX_FINITE_FLOAT
    if not np.isfinite(condition):
        condition = _MAX_FINITE_FLOAT

    factors = singular_values / (
        singular_values * singular_values + DAMPING_LAMBDA**2
    )
    scaled_wrench = vt.T @ ((u.T @ target) * factors)
    wrench = scale @ scaled_wrench
    # Damping guarantees a finite result for finite inputs, including singular
    # Jacobians.  Guard conversion overflow so diagnostics remain JSON-safe.
    if not np.isfinite(wrench).all():
        wrench = np.nan_to_num(
            wrench, nan=0.0, posinf=_MAX_FINITE_FLOAT, neginf=-_MAX_FINITE_FLOAT
        )
    residual = float(np.linalg.norm(jacobian.T @ wrench - tau))
    relative_residual = residual / max(float(np.linalg.norm(tau)), 1.0e-9)
    if not np.isfinite(relative_residual):
        relative_residual = _MAX_FINITE_FLOAT
    valid = bool(
        rank == 6
        and condition <= CONDITION_THRESHOLD
        and relative_residual <= RELATIVE_RESIDUAL_THRESHOLD
    )
    return wrench, float(condition), float(relative_residual), valid


class EndpointWrenchEstimator:
    """Lazy CPU estimator for two gravity-uncompensated apparent hand wrenches.

    Construction is cheap.  The first :meth:`estimate` or :meth:`warmup` call
    pays PyRoki model construction and JAX compilation costs.  Only hand forward
    kinematics are differentiated; collision distances are not evaluated by
    the compiled kernel.
    """

    assumptions = {
        "torque": "joint torque, not motor torque",
        "compensation": "none (no gravity, inertia, or friction subtraction)",
        "meaning": "apparent equivalent wrench; not identified contact force or safety limit",
        "axes": "pelvis/base",
        "wrench_convention": "robot-on-environment, J.T @ wrench = tau_joint",
        "reference_length_m": REFERENCE_LENGTH_M,
        "damping_lambda_dimensionless": DAMPING_LAMBDA,
        "condition_threshold": CONDITION_THRESHOLD,
        "relative_residual_threshold": RELATIVE_RESIDUAL_THRESHOLD,
        "threshold_meaning": "diagnostic only; not confidence or safety guarantees",
    }

    def __init__(self) -> None:
        self._initialize_lock = threading.Lock()
        self._initialized = False
        self._adapter = None
        self._hand_linearize_jit = None
        self._contacts: np.ndarray | None = None

    def _initialize(self) -> None:
        if self._initialized:
            return
        with self._initialize_lock:
            if self._initialized:
                return

            import jax
            import jax.numpy as jnp
            from igris_pyroki.bimanual_movel_pyroki import BimanualMoveLPyroki
            from igris_pyroki.bimanual_object_runtime import calibrate_box_contacts
            from igris_pyroki.palm_contact import rcv_friction_clamp_frames

            if jax.default_backend() != "cpu":
                raise RuntimeError("JAX selected a non-CPU backend")

            adapter = BimanualMoveLPyroki()
            arm_indices = jnp.asarray(adapter._arm_indices)
            target_indices = jnp.asarray(adapter._target_indices)
            robot = adapter.ik.robot

            # Deliberately independent of BimanualMoveLPyroki.linearize(): that
            # method also differentiates collision distances.  This telemetry
            # kernel differentiates only the two hand FK poses.
            def hands_from_arm(q_template, q_arm):
                q_pyroki = q_template.at[arm_indices].set(q_arm)
                return robot.forward_kinematics(q_pyroki)[target_indices]

            def hand_linearize(q_template, q_arm):
                hands = hands_from_arm(q_template, q_arm)
                derivatives = jax.jacfwd(hands_from_arm, argnums=1)(q_template, q_arm)
                return hands, derivatives

            q_default = adapter.to_pyroki(np.zeros(SDK_DOF, dtype=np.float64))
            physical = rcv_friction_clamp_frames(robot, q_default)
            root_to_palms = np.stack(
                [
                    np.r_[frame.pose.wxyz, frame.pose.position]
                    for frame in (physical.left, physical.right)
                ]
            )
            contacts = np.asarray(
                calibrate_box_contacts(root_to_palms), dtype=np.float64
            )
            if contacts.shape != (2, 7) or not np.isfinite(contacts).all():
                raise ValueError("calibrated contacts must have finite shape (2, 7)")

            self._adapter = adapter
            self._contacts = contacts
            self._hand_linearize_jit = jax.jit(hand_linearize)
            self._initialized = True

    def warmup(self, q_sdk: Sequence[float] | None = None) -> None:
        """Build and compile the CPU hand-FK-only kernel for one finite pose."""

        q = np.zeros(SDK_DOF) if q_sdk is None else _finite_vector(q_sdk, "q_sdk")
        self._linearize(q)

    def _linearize(
        self, q_sdk: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        self._initialize()
        assert self._adapter is not None
        assert self._hand_linearize_jit is not None
        q_pyroki = self._adapter.to_pyroki(q_sdk)
        q_arm = q_pyroki[self._adapter._arm_indices]
        hands_raw, derivatives_raw = self._hand_linearize_jit(q_pyroki, q_arm)
        hands = np.asarray(hands_raw, dtype=np.float64)
        derivatives = np.asarray(derivatives_raw, dtype=np.float64)
        if hands.shape != (2, 7) or derivatives.shape != (2, 7, 14):
            raise ValueError("PyRoki returned unexpected hand FK/Jacobian shapes")
        if not np.isfinite(hands).all() or not np.isfinite(derivatives).all():
            raise ValueError("PyRoki returned non-finite hand FK/Jacobian values")
        jacobians = tuple(
            np.vstack(
                (
                    derivatives[side, 4:, :],
                    _spatial_angular_jacobian(
                        hands[side, :4], derivatives[side, :4, :]
                    ),
                )
            )
            for side in range(2)
        )
        return hands, jacobians  # type: ignore[return-value]

    def estimate(self, q_sdk: Sequence[float], tau_joint: Sequence[float]) -> dict:
        """Estimate left/right apparent TCP wrenches from 31 joint torques.

        The result contains only JSON-compatible finite scalars and lists.
        ``valid`` is false for rank deficiency, scaled condition above 100, or
        relative torque residual above 0.2.  Those are visualization diagnostics,
        not confidence or physical-safety guarantees.
        """

        q = _finite_vector(q_sdk, "q_sdk")
        tau = _finite_vector(tau_joint, "tau_joint")
        hands, root_jacobians = self._linearize(q)
        assert self._contacts is not None

        tcp_position = np.empty((2, 3), dtype=np.float64)
        tcp_wxyz = np.empty((2, 4), dtype=np.float64)
        force = np.empty((2, 3), dtype=np.float64)
        moment = np.empty((2, 3), dtype=np.float64)
        condition: list[float] = []
        residual: list[float] = []
        valid: list[bool] = []

        for side, arm_start in enumerate(ARM_STARTS):
            root_rotation = _rotation_matrix(hands[side, :4])
            offset = root_rotation @ self._contacts[side, 4:]
            tcp_position[side] = hands[side, 4:] + offset
            tcp_wxyz[side] = _quaternion_multiply(
                hands[side, :4], self._contacts[side, :4]
            )
            side_jacobian = _shift_jacobian_to_tcp(
                root_jacobians[side][:, side * 7 : side * 7 + 7], offset
            )
            wrench, side_condition, side_residual, side_valid = _solve_wrench(
                side_jacobian, tau[arm_start : arm_start + 7]
            )
            force[side] = wrench[:3]
            moment[side] = wrench[3:]
            condition.append(side_condition)
            residual.append(side_residual)
            valid.append(side_valid)

        return {
            "q": q.tolist(),
            "tcp_position": tcp_position.tolist(),
            "tcp_wxyz": tcp_wxyz.tolist(),
            "force": force.tolist(),
            "moment": moment.tolist(),
            "condition": condition,
            "residual": residual,
            "valid": valid,
        }


__all__ = ["EndpointWrenchEstimator"]
