"""Pure-NumPy lexicographic differential QP for one shared object twist.

The caller supplies common-frame relations
``J_i qdot ~= M_i V_O + c_i``.  Frame adjoints, kinematics, targets, and
transport stay upstream.  The decision is ``[qdot, V_O]`` and priorities are
solved sequentially:

1. minimize the combined signed bilateral relation residual and lock its
   achieved 12-vector exactly;
2. jointly optimize object reference, optional soft right-IMU angular effort,
   object damping/continuity and optional joint effort/continuity, then lock
   the achieved task output;
3. minimize joint damping and continuity in the remaining null space.

Every qdot box and caller linear inequality remains hard at all levels.  No
single huge weight approximates the hierarchy, and every failure is fail
closed with no joint or object candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from igris_pyroki.palm_horizontal import PalmHorizontalTask

from igris_pyroki.bimanual_movel import (
    BimanualMoveLConfig,
    LinearVelocityConstraints,
    VelocityBounds,
    _box_inequalities,
    _compile_linear_inequalities,
    _equality_inequality_qp,
    _intersect_bounds,
    _phase_one_inequalities,
)


TWIST_DIM = 6


def _array(value: object, name: str, *, ndim: int) -> np.ndarray:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite {ndim}-D array") from exc
    if result.ndim != ndim or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite {ndim}-D array")
    return result


def _readonly(value: np.ndarray | None) -> np.ndarray | None:
    if value is None:
        return None
    result = np.array(value, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class BimanualObjectQPConfig:
    object_reference_weight: float = 1.0
    imu_effort_weight: float = 1.0
    qdot_damping_weight: float = 1.0e-3
    qdot_continuity_weight: float = 0.1
    object_damping_weight: float = 1.0e-3
    object_continuity_weight: float = 0.1
    tracking_qdot_damping_weight: float = 0.0
    tracking_qdot_continuity_weight: float = 0.0
    priority_tolerance: float = 1.0e-9
    bound_tolerance: float = 1.0e-10
    stationarity_tolerance: float = 1.0e-10
    max_iterations: int = 256

    def __post_init__(self) -> None:
        positive = (
            "object_reference_weight",
            "imu_effort_weight",
            "qdot_damping_weight",
            "object_damping_weight",
            "priority_tolerance",
            "bound_tolerance",
            "stationarity_tolerance",
        )
        nonnegative = (
            "qdot_continuity_weight", "object_continuity_weight",
            "tracking_qdot_damping_weight", "tracking_qdot_continuity_weight",
        )
        for name in positive + nonnegative:
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in positive and value <= 0.0:
                raise ValueError(f"{name} must be positive")
            if name in nonnegative and value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        if isinstance(self.max_iterations, bool) or int(self.max_iterations) <= 0:
            raise ValueError("max_iterations must be a positive integer")
        object.__setattr__(self, "max_iterations", int(self.max_iterations))


@dataclass(frozen=True)
class BimanualObjectQPDiagnostics:
    termination: str
    iterations_by_priority: tuple[int, ...]
    left_attachment_residual_norm: float | None
    right_attachment_residual_norm: float | None
    object_reference_residual_norm: float | None
    imu_effort_residual_norm: float | None
    hard_max_violation: float | None
    priority_preservation_error: float | None
    effective_lower: np.ndarray | None = None
    effective_upper: np.ndarray | None = None
    bound_labels: tuple[str, ...] = ()
    active_linear_constraints: tuple[str, ...] = ()
    object_damping_residual_norm: float | None = None
    object_continuity_residual_norm: float | None = None
    horizontal_error: float | None = None
    horizontal_rate_residual: float | None = None
    horizontal_degenerate: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "effective_lower", _readonly(self.effective_lower))
        object.__setattr__(self, "effective_upper", _readonly(self.effective_upper))


@dataclass(frozen=True)
class BimanualObjectQPResult:
    success: bool
    qdot: np.ndarray | None
    object_twist: np.ndarray | None
    attachment_residuals: np.ndarray | None
    reasons: tuple[str, ...]
    diagnostics: BimanualObjectQPDiagnostics

    def __post_init__(self) -> None:
        candidates_present = self.qdot is not None and self.object_twist is not None
        if type(self.success) is not bool or self.success != candidates_present:
            raise ValueError("successful result must contain both candidates")
        if self.success and (self.reasons or self.attachment_residuals is None):
            raise ValueError("successful result requires residuals and no reasons")
        if not self.success and (not self.reasons or self.attachment_residuals is not None):
            raise ValueError("failed result requires reasons and no residual candidate")
        object.__setattr__(self, "qdot", _readonly(self.qdot))
        object.__setattr__(self, "object_twist", _readonly(self.object_twist))
        object.__setattr__(self, "attachment_residuals", _readonly(self.attachment_residuals))


def _failure(
    reason: str,
    termination: str,
    *,
    iterations: tuple[int, ...] = (),
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    labels: tuple[str, ...] = (),
    hard_violation: float | None = None,
) -> BimanualObjectQPResult:
    return BimanualObjectQPResult(
        False,
        None,
        None,
        None,
        (reason,),
        BimanualObjectQPDiagnostics(
            termination,
            iterations,
            None,
            None,
            None,
            None,
            hard_violation,
            None,
            lower,
            upper,
            labels,
        ),
    )


def _level_qp(
    task: np.ndarray,
    target: np.ndarray,
    equality: np.ndarray,
    inequality: np.ndarray,
    inequality_upper: np.ndarray,
    initial: np.ndarray,
    numerical_config: BimanualMoveLConfig,
) -> tuple[np.ndarray, int, bool]:
    hessian = task.T @ task
    linear = task.T @ target
    candidate, iterations, _, converged = _equality_inequality_qp(
        hessian,
        linear,
        equality,
        inequality,
        inequality_upper,
        initial,
        config=numerical_config,
    )
    return candidate, iterations, converged


def solve_bimanual_object_qp(
    left_jacobian: Sequence[Sequence[float]],
    right_jacobian: Sequence[Sequence[float]],
    left_object_map: Sequence[Sequence[float]],
    right_object_map: Sequence[Sequence[float]],
    left_relation_offset: Sequence[float],
    right_relation_offset: Sequence[float],
    desired_object_twist: Sequence[float],
    previous_qdot: Sequence[float],
    previous_object_twist: Sequence[float],
    velocity_bounds: VelocityBounds,
    *,
    position_derived_bounds: VelocityBounds | None = None,
    acceleration_derived_bounds: VelocityBounds | None = None,
    additional_bounds: Sequence[VelocityBounds] = (),
    linear_velocity_constraints: Sequence[LinearVelocityConstraints] = (),
    right_imu_angular_velocity: Sequence[float] | None = None,
    secondary_tracking: tuple[np.ndarray, np.ndarray] | None = None,
    palm_horizontal: PalmHorizontalTask | None = None,
    posture_tracking: tuple[np.ndarray, np.ndarray] | None = None,
    config: BimanualObjectQPConfig | None = None,
) -> BimanualObjectQPResult:
    """Solve the three-level object-centric differential hierarchy."""

    active_config = BimanualObjectQPConfig() if config is None else config
    if not isinstance(active_config, BimanualObjectQPConfig):
        return _failure("invalid_input", "invalid_config")
    try:
        left_j = _array(left_jacobian, "left_jacobian", ndim=2)
        right_j = _array(right_jacobian, "right_jacobian", ndim=2)
        left_map = _array(left_object_map, "left_object_map", ndim=2)
        right_map = _array(right_object_map, "right_object_map", ndim=2)
        left_offset = _array(left_relation_offset, "left_relation_offset", ndim=1)
        right_offset = _array(right_relation_offset, "right_relation_offset", ndim=1)
        desired = _array(desired_object_twist, "desired_object_twist", ndim=1)
        previous_q = _array(previous_qdot, "previous_qdot", ndim=1)
        previous_object = _array(
            previous_object_twist, "previous_object_twist", ndim=1
        )
        if left_j.shape[0] != TWIST_DIM or right_j.shape != left_j.shape:
            raise ValueError("hand jacobians must have equal shape (6, n)")
        n_joints = left_j.shape[1]
        extra_task = np.zeros((0, n_joints + TWIST_DIM))
        extra_target = np.zeros(0)
        posture_task = posture_target = None
        if posture_tracking is not None:
            posture_task = _array(posture_tracking[0], "posture_task", ndim=2)
            posture_target = _array(posture_tracking[1], "posture_target", ndim=1)
            if posture_task.shape != (posture_target.size, n_joints + TWIST_DIM):
                raise ValueError("posture tracking dimensions mismatch")
        if secondary_tracking is not None:
            extra_task = _array(secondary_tracking[0], "secondary_task", ndim=2)
            extra_target = _array(secondary_tracking[1], "secondary_target", ndim=1)
            if extra_task.shape != (extra_target.size, n_joints + TWIST_DIM):
                raise ValueError("secondary tracking dimensions mismatch")
        if n_joints == 0 or previous_q.shape != (n_joints,):
            raise ValueError("joint dimensions are inconsistent")
        if left_map.shape != (TWIST_DIM, TWIST_DIM) or right_map.shape != left_map.shape:
            raise ValueError("object maps must each have shape (6, 6)")
        for value in (left_offset, right_offset, desired, previous_object):
            if value.shape != (TWIST_DIM,):
                raise ValueError("twist inputs must each have shape (6,)")
        if not isinstance(velocity_bounds, VelocityBounds):
            raise ValueError("velocity_bounds must be VelocityBounds")
        optional_bounds = (position_derived_bounds, acceleration_derived_bounds)
        if any(
            item is not None and not isinstance(item, VelocityBounds)
            for item in optional_bounds
        ):
            raise ValueError("derived bounds must be VelocityBounds or None")
        bound_sets = (velocity_bounds,) + tuple(
            item for item in optional_bounds if item is not None
        )
        bound_sets += tuple(additional_bounds)
        lower, upper, bound_labels = _intersect_bounds(bound_sets, n_joints)
        user_matrix, user_upper, user_labels = _compile_linear_inequalities(
            tuple(linear_velocity_constraints), n_joints
        )
        imu_target = (
            None
            if right_imu_angular_velocity is None
            else _array(
                right_imu_angular_velocity,
                "right_imu_angular_velocity",
                ndim=1,
            )
        )
        if imu_target is not None and imu_target.shape != (3,):
            raise ValueError("right_imu_angular_velocity must have shape (3,)")
        if palm_horizontal is not None and not isinstance(palm_horizontal, PalmHorizontalTask):
            raise ValueError("palm_horizontal must be PalmHorizontalTask")
    except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
        return _failure("invalid_input", "invalid_input")

    if np.any(lower > upper):
        return _failure(
            "inconsistent_velocity_bounds",
            "infeasible_bounds",
            lower=lower,
            upper=upper,
            labels=bound_labels,
        )

    numerical_config = BimanualMoveLConfig(
        equality_tolerance=active_config.priority_tolerance,
        bound_tolerance=active_config.bound_tolerance,
        stationarity_tolerance=active_config.stationarity_tolerance,
        max_iterations=active_config.max_iterations,
    )
    q_feasible = np.clip(np.zeros(n_joints), lower, upper)
    feasibility_iterations = 0
    if user_matrix.shape[0]:
        try:
            q_feasible, feasibility_iterations, violation, converged = (
                _phase_one_inequalities(
                    np.zeros((0, n_joints)),
                    np.zeros(0),
                    user_matrix,
                    user_upper,
                    lower,
                    upper,
                    q_feasible,
                    config=numerical_config,
                )
            )
        except np.linalg.LinAlgError:
            return _failure("numerical_failure", "hard_feasibility_failure")
        if not converged or violation > active_config.bound_tolerance:
            return _failure(
                "hard_constraints_infeasible",
                "hard_constraints_infeasible",
                iterations=(feasibility_iterations,),
                lower=lower,
                upper=upper,
                labels=bound_labels,
                hard_violation=violation,
            )

    box_matrix, box_upper = _box_inequalities(lower, upper)
    hard_q_matrix = np.vstack((box_matrix, user_matrix))
    hard_upper = np.concatenate((box_upper, user_upper))
    hard_matrix = np.column_stack(
        (hard_q_matrix, np.zeros((hard_q_matrix.shape[0], TWIST_DIM)))
    )
    decision_size = n_joints + TWIST_DIM
    initial = np.concatenate((q_feasible, np.zeros(TWIST_DIM)))
    level1_task = np.vstack(
        (
            np.column_stack((left_j, -left_map)),
            np.column_stack((right_j, -right_map)),
        )
    )
    level1_target = np.concatenate((left_offset, right_offset))

    try:
        level1, iterations1, converged1 = _level_qp(
            level1_task,
            level1_target,
            np.zeros((0, decision_size)),
            hard_matrix,
            hard_upper,
            initial,
            numerical_config,
        )
        if not converged1:
            return _failure(
                "priority_1_iteration_limit",
                "priority_1_iteration_limit",
                iterations=(feasibility_iterations, iterations1),
                lower=lower,
                upper=upper,
                labels=bound_labels,
            )
        level1_locked_output = level1_task @ level1

        reference_map = np.eye(TWIST_DIM)
        if palm_horizontal is not None:
            reference_map[3:, 3:] = palm_horizontal.reference_projector
        object_rows = math.sqrt(active_config.object_reference_weight) * np.column_stack(
            (np.zeros((TWIST_DIM, n_joints)), reference_map)
        )
        level2_tasks = [object_rows]
        level2_targets = [math.sqrt(active_config.object_reference_weight) * reference_map @ desired]
        if palm_horizontal is not None:
            rows, target = palm_horizontal.rows(decision_size)
            level2_tasks.append(rows)
            level2_targets.append(target)
        object_damping_rows = math.sqrt(
            active_config.object_damping_weight
        ) * np.column_stack((np.zeros((TWIST_DIM, n_joints)), np.eye(TWIST_DIM)))
        level2_tasks.append(object_damping_rows)
        level2_targets.append(np.zeros(TWIST_DIM))
        if active_config.object_continuity_weight > 0.0:
            continuity_scale = math.sqrt(active_config.object_continuity_weight)
            level2_tasks.append(
                continuity_scale
                * np.column_stack(
                    (np.zeros((TWIST_DIM, n_joints)), np.eye(TWIST_DIM))
                )
            )
            level2_targets.append(continuity_scale * previous_object)
        if imu_target is not None:
            level2_tasks.append(
                math.sqrt(active_config.imu_effort_weight)
                * np.column_stack((reference_map[3:, 3:] @ right_j[3:], np.zeros((3, TWIST_DIM))))
            )
            level2_targets.append(math.sqrt(active_config.imu_effort_weight) * reference_map[3:, 3:] @ imu_target)
        # Penalize amplified weak-direction motion BEFORE object motion is
        # locked. Null-space-only damping cannot alter that locked motion.
        joint_rows = np.column_stack((np.eye(n_joints), np.zeros((n_joints, TWIST_DIM))))
        physical_tasks = list(level2_tasks)
        if active_config.tracking_qdot_damping_weight > 0.0:
            scale = math.sqrt(active_config.tracking_qdot_damping_weight)
            level2_tasks.append(scale * joint_rows)
            level2_targets.append(np.zeros(n_joints))
        if active_config.tracking_qdot_continuity_weight > 0.0:
            scale = math.sqrt(active_config.tracking_qdot_continuity_weight)
            level2_tasks.append(scale * joint_rows)
            level2_targets.append(scale * previous_q)
        if extra_target.size:
            level2_tasks.append(extra_task)
            level2_targets.append(extra_target)
            physical_tasks.append(extra_task)
        level2_task = np.vstack(level2_tasks)
        level2_target = np.concatenate(level2_targets)
        level2, iterations2, converged2 = _level_qp(
            level2_task,
            level2_target,
            level1_task,
            hard_matrix,
            hard_upper,
            level1,
            numerical_config,
        )
        if not converged2:
            return _failure(
                "priority_2_iteration_limit",
                "priority_2_iteration_limit",
                iterations=(feasibility_iterations, iterations1, iterations2),
                lower=lower,
                upper=upper,
                labels=bound_labels,
            )
        # Preserve physical tasks, not joint regularizer outputs, when using
        # a null-space posture objective. Otherwise identity damping freezes
        # every joint and leaves no freedom for priority 3.
        level2_lock = level2_task if posture_task is None else np.vstack(physical_tasks)
        level2_locked_output = level2_lock @ level2
        locked_matrix = np.vstack((level1_task, level2_lock))
        q_scale = math.sqrt(
            active_config.qdot_damping_weight + active_config.qdot_continuity_weight
        )
        level3_task = q_scale * np.column_stack(
            (np.eye(n_joints), np.zeros((n_joints, TWIST_DIM)))
        )
        level3_target = (
            active_config.qdot_continuity_weight / q_scale * previous_q
        )
        if posture_task is not None:
            level3_task = np.vstack((level3_task, posture_task))
            level3_target = np.r_[level3_target, posture_target]
        final, iterations3, converged3 = _level_qp(
            level3_task,
            level3_target,
            locked_matrix,
            hard_matrix,
            hard_upper,
            level2,
            numerical_config,
        )
    except np.linalg.LinAlgError:
        return _failure(
            "numerical_failure",
            "linear_algebra_failure",
            lower=lower,
            upper=upper,
            labels=bound_labels,
        )

    iterations = (feasibility_iterations, iterations1, iterations2, iterations3)
    if not converged3:
        return _failure(
            "priority_3_iteration_limit",
            "priority_3_iteration_limit",
            iterations=iterations,
            lower=lower,
            upper=upper,
            labels=bound_labels,
        )

    qdot = final[:n_joints]
    object_twist = final[n_joints:]
    attachment_vector = level1_task @ final - level1_target
    attachment_residuals = attachment_vector.reshape(2, TWIST_DIM)
    lower_violation = float(np.max(lower - qdot, initial=0.0))
    upper_violation = float(np.max(qdot - upper, initial=0.0))
    linear_violation = float(np.max(user_matrix @ qdot - user_upper, initial=0.0))
    hard_violation = max(lower_violation, upper_violation, linear_violation)
    level1_preservation = float(
        np.max(np.abs(level1_task @ final - level1_locked_output), initial=0.0)
    )
    level2_preservation = float(
        np.max(np.abs(level2_lock @ final - level2_locked_output), initial=0.0)
    )
    preservation = max(level1_preservation, level2_preservation)
    if (
        not np.isfinite(final).all()
        or hard_violation > active_config.bound_tolerance
        or preservation > active_config.priority_tolerance
    ):
        return _failure(
            "candidate_verification_failed",
            "verification_failure",
            iterations=iterations,
            lower=lower,
            upper=upper,
            labels=bound_labels,
            hard_violation=hard_violation,
        )

    active_labels = tuple(
        label
        for label, value, limit in zip(
            user_labels, user_matrix @ qdot, user_upper, strict=True
        )
        if value >= limit - active_config.bound_tolerance
    )
    imu_residual = (
        None
        if imu_target is None
        else float(np.linalg.norm(right_j[3:] @ qdot - imu_target))
    )
    diagnostics = BimanualObjectQPDiagnostics(
        "optimal",
        iterations,
        float(np.linalg.norm(attachment_residuals[0])),
        float(np.linalg.norm(attachment_residuals[1])),
        float(np.linalg.norm(object_twist - desired)),
        imu_residual,
        hard_violation,
        preservation,
        lower,
        upper,
        bound_labels,
        active_labels,
        object_damping_residual_norm=float(np.linalg.norm(object_twist)),
        object_continuity_residual_norm=float(
            np.linalg.norm(object_twist - previous_object)
        ),
        horizontal_error=None if palm_horizontal is None else palm_horizontal.error,
        horizontal_rate_residual=None if palm_horizontal is None else float(
            palm_horizontal.angular_row @ object_twist[3:] - palm_horizontal.target_rate),
        horizontal_degenerate=False if palm_horizontal is None else palm_horizontal.degenerate,
    )
    return BimanualObjectQPResult(
        True,
        qdot,
        object_twist,
        attachment_residuals,
        (),
        diagnostics,
    )
