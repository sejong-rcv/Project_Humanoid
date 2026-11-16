"""Command-free bimanual MoveL velocity QP.

The numerical core in this module deliberately knows nothing about robot
models, poses, frames, clocks, or command transports.  A caller linearizes
both Cartesian tasks into ``J @ qdot ~= desired_twist`` in one common frame,
derives all velocity boxes, and (when a rigid grasp is captured) supplies the
linear equality which preserves it.

The solved convex problem is::

    min 0.5 * wr * ||Jr qdot - vr||^2
      + 0.5 * wl * ||Jl qdot - vl||^2
      + 0.5 * wd * ||qdot||^2
      + 0.5 * wc * ||qdot - qdot_previous||^2

subject to every supplied velocity box, caller-supplied linear velocity
inequality, and, optionally, ``A qdot = b``.
Only NumPy dense linear algebra is used.  Any invalid, infeasible, non-finite,
or numerically unverifiable solve fails closed with ``qdot is None``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


TWIST_DIM = 6


def _array(value: object, name: str, *, ndim: int) -> np.ndarray:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite {ndim}-D array") from exc
    if result.ndim != ndim or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite {ndim}-D array")
    return result


def _readonly(value: np.ndarray) -> np.ndarray:
    value.setflags(write=False)
    return value


def _limit_array(value: object, name: str) -> np.ndarray:
    """Copy a 1-D constraint limit, allowing one-sided infinities."""

    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a 1-D array without NaN") from exc
    if result.ndim != 1 or np.isnan(result).any():
        raise ValueError(f"{name} must be a 1-D array without NaN")
    return result


@dataclass(frozen=True)
class VelocityBounds:
    """One caller-derived qdot box, retained with a diagnostic label.

    ``lower > upper`` is intentionally accepted here.  That makes an empty
    intersection an ordinary, fail-closed solve result rather than an
    exception raised while preparing controller inputs.
    """

    lower: np.ndarray
    upper: np.ndarray
    label: str = "velocity"

    def __post_init__(self) -> None:
        lower = _array(self.lower, "lower", ndim=1)
        upper = _array(self.upper, "upper", ndim=1)
        if lower.shape != upper.shape or lower.size == 0:
            raise ValueError("lower and upper must be non-empty and have equal shape")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("label must be a non-empty string")
        object.__setattr__(self, "lower", _readonly(lower))
        object.__setattr__(self, "upper", _readonly(upper))

    @property
    def n_joints(self) -> int:
        return int(self.lower.size)

    @property
    def viable(self) -> bool:
        return bool(np.all(self.lower <= self.upper))

    @classmethod
    def symmetric(cls, limit: Sequence[float], *, label: str = "velocity") -> "VelocityBounds":
        limit_array = _array(limit, "limit", ndim=1)
        if np.any(limit_array < 0.0):
            raise ValueError("limit must be non-negative")
        return cls(-limit_array, limit_array, label)


@dataclass(frozen=True)
class LinearVelocityConstraints:
    """Hard rows ``lower <= matrix @ qdot <= upper``.

    A row may be one-sided by using ``-np.inf`` or ``np.inf``.  As with
    :class:`VelocityBounds`, contradictory limits remain representable so the
    QP can return a normal fail-closed infeasibility result.
    """

    matrix: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    label: str = "linear_velocity"

    def __post_init__(self) -> None:
        matrix = _array(self.matrix, "constraint matrix", ndim=2)
        lower = _limit_array(self.lower, "constraint lower")
        upper = _limit_array(self.upper, "constraint upper")
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("constraint matrix must be non-empty")
        if lower.shape != (matrix.shape[0],) or upper.shape != lower.shape:
            raise ValueError("constraint limits must match matrix rows")
        if np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
            raise ValueError("constraint lower/upper infinity directions are invalid")
        if np.any(np.isneginf(lower) & np.isposinf(upper)):
            raise ValueError("each constraint row must have at least one finite limit")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("label must be a non-empty string")
        object.__setattr__(self, "matrix", _readonly(matrix))
        object.__setattr__(self, "lower", _readonly(lower))
        object.__setattr__(self, "upper", _readonly(upper))

    @property
    def n_joints(self) -> int:
        return int(self.matrix.shape[1])

    @property
    def n_rows(self) -> int:
        return int(self.matrix.shape[0])


@dataclass(frozen=True)
class RigidRelativeConstraint:
    """Caller-supplied rigid relative-hand linearization ``A qdot = b``.

    Frame adjoints and captured-pose error feedback belong upstream.  For the
    simple case where both twists already use the same coordinates,
    :meth:`from_hand_jacobians` constructs ``(Jl - Jr) qdot = relative_twist``.
    """

    jacobian: np.ndarray
    target_velocity: np.ndarray

    def __post_init__(self) -> None:
        jacobian = _array(self.jacobian, "relative jacobian", ndim=2)
        target = _array(self.target_velocity, "relative target_velocity", ndim=1)
        if jacobian.shape[0] == 0 or jacobian.shape[1] == 0:
            raise ValueError("relative jacobian must be non-empty")
        if target.shape != (jacobian.shape[0],):
            raise ValueError("relative target_velocity must match jacobian rows")
        object.__setattr__(self, "jacobian", _readonly(jacobian))
        object.__setattr__(self, "target_velocity", _readonly(target))

    @classmethod
    def from_hand_jacobians(
        cls,
        left_jacobian: Sequence[Sequence[float]],
        right_jacobian: Sequence[Sequence[float]],
        relative_twist: Sequence[float] | None = None,
    ) -> "RigidRelativeConstraint":
        left = _array(left_jacobian, "left_jacobian", ndim=2)
        right = _array(right_jacobian, "right_jacobian", ndim=2)
        if left.shape != right.shape:
            raise ValueError("left and right jacobians must have equal shape")
        target = (
            np.zeros(left.shape[0], dtype=np.float64)
            if relative_twist is None
            else _array(relative_twist, "relative_twist", ndim=1)
        )
        return cls(left - right, target)


@dataclass(frozen=True)
class BimanualMoveLConfig:
    """Weights and numerical acceptance tolerances for one MoveL QP."""

    right_leader_weight: float = 100.0
    left_follower_weight: float = 10.0
    qdot_damping_weight: float = 1.0e-3
    qdot_continuity_weight: float = 0.1
    equality_tolerance: float = 1.0e-9
    bound_tolerance: float = 1.0e-10
    stationarity_tolerance: float = 1.0e-9
    max_iterations: int = 256

    def __post_init__(self) -> None:
        names = (
            "right_leader_weight",
            "left_follower_weight",
            "qdot_damping_weight",
            "qdot_continuity_weight",
            "equality_tolerance",
            "bound_tolerance",
            "stationarity_tolerance",
        )
        for name in names:
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.right_leader_weight <= 0.0:
            raise ValueError("right_leader_weight must be positive")
        if self.left_follower_weight < 0.0:
            raise ValueError("left_follower_weight must be non-negative")
        if self.right_leader_weight <= self.left_follower_weight:
            raise ValueError("right leader weight must exceed left follower weight")
        if self.qdot_damping_weight <= 0.0:
            raise ValueError("qdot_damping_weight must be positive")
        if self.qdot_continuity_weight < 0.0:
            raise ValueError("qdot_continuity_weight must be non-negative")
        if min(
            self.equality_tolerance,
            self.bound_tolerance,
            self.stationarity_tolerance,
        ) <= 0.0:
            raise ValueError("numerical tolerances must be positive")
        if isinstance(self.max_iterations, bool) or int(self.max_iterations) <= 0:
            raise ValueError("max_iterations must be a positive integer")
        object.__setattr__(self, "max_iterations", int(self.max_iterations))


@dataclass(frozen=True)
class BimanualMoveLDiagnostics:
    """Auditable solve outcome, including task and hard-constraint residuals."""

    termination: str
    iterations: int
    objective: float | None
    right_residual_norm: float | None
    left_residual_norm: float | None
    relative_equality_residual_norm: float | None
    stationarity_residual_norm: float | None
    effective_lower: np.ndarray | None
    effective_upper: np.ndarray | None
    active_lower: tuple[int, ...] = ()
    active_upper: tuple[int, ...] = ()
    bound_labels: tuple[str, ...] = ()
    linear_inequality_max_violation: float | None = None
    active_linear_constraints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("effective_lower", "effective_upper"):
            value = getattr(self, name)
            if value is not None:
                array = np.array(value, dtype=np.float64, copy=True)
                object.__setattr__(self, name, _readonly(array))


@dataclass(frozen=True)
class BimanualMoveLResult:
    """Fail-closed result.  A failed result never contains a new candidate."""

    success: bool
    qdot: np.ndarray | None
    reasons: tuple[str, ...]
    diagnostics: BimanualMoveLDiagnostics

    def __post_init__(self) -> None:
        if type(self.success) is not bool:
            raise ValueError("success must be bool")
        if self.success != (self.qdot is not None):
            raise ValueError("only successful results may contain qdot")
        if self.success and self.reasons:
            raise ValueError("successful results may not contain failure reasons")
        if not self.success and not self.reasons:
            raise ValueError("failed results must contain at least one reason")
        if self.qdot is not None:
            qdot = _array(self.qdot, "qdot", ndim=1)
            object.__setattr__(self, "qdot", _readonly(qdot))

    @property
    def velocity(self) -> np.ndarray | None:
        """Alias useful to controller code which calls joint rate ``velocity``."""

        return self.qdot


def _failure(
    reason: str,
    *,
    termination: str,
    iterations: int = 0,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    labels: tuple[str, ...] = (),
    equality_residual: float | None = None,
    inequality_violation: float | None = None,
) -> BimanualMoveLResult:
    diagnostics = BimanualMoveLDiagnostics(
        termination=termination,
        iterations=iterations,
        objective=None,
        right_residual_norm=None,
        left_residual_norm=None,
        relative_equality_residual_norm=equality_residual,
        stationarity_residual_norm=None,
        effective_lower=lower,
        effective_upper=upper,
        bound_labels=labels,
        linear_inequality_max_violation=inequality_violation,
    )
    return BimanualMoveLResult(False, None, (reason,), diagnostics)


def _intersect_bounds(
    bound_sets: tuple[VelocityBounds, ...], n_joints: int
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    if not bound_sets:
        raise ValueError("at least one velocity bound set is required")
    if any(not isinstance(bounds, VelocityBounds) for bounds in bound_sets):
        raise ValueError("all bound sets must be VelocityBounds")
    if any(bounds.n_joints != n_joints for bounds in bound_sets):
        raise ValueError("all bound sets must match the jacobian joint count")
    lower = np.maximum.reduce([bounds.lower for bounds in bound_sets])
    upper = np.minimum.reduce([bounds.upper for bounds in bound_sets])
    return lower, upper, tuple(bounds.label for bounds in bound_sets)


def _compile_linear_inequalities(
    constraints: tuple[LinearVelocityConstraints, ...], n_joints: int
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Compile two-sided public rows into canonical ``G @ qdot <= h`` rows."""

    matrices: list[np.ndarray] = []
    limits: list[float] = []
    labels: list[str] = []
    for constraint in constraints:
        if not isinstance(constraint, LinearVelocityConstraints):
            raise ValueError("linear constraints must be LinearVelocityConstraints")
        if constraint.n_joints != n_joints:
            raise ValueError("linear constraints must match the joint count")
        for row in range(constraint.n_rows):
            if np.isfinite(constraint.lower[row]):
                matrices.append(-constraint.matrix[row])
                limits.append(float(-constraint.lower[row]))
                labels.append(f"{constraint.label}:lower[{row}]")
            if np.isfinite(constraint.upper[row]):
                matrices.append(constraint.matrix[row])
                limits.append(float(constraint.upper[row]))
                labels.append(f"{constraint.label}:upper[{row}]")
    if not matrices:
        return (
            np.zeros((0, n_joints), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            (),
        )
    return np.vstack(matrices), np.asarray(limits), tuple(labels)


def _box_inequalities(
    lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = lower.size
    identity = np.eye(n, dtype=np.float64)
    return np.vstack((-identity, identity)), np.concatenate((-lower, upper))


def _bound_least_squares(
    a: np.ndarray,
    b: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, int, bool]:
    """Minimize ``||a @ x - b||`` inside a box using a primal active set."""

    n = lower.size
    x = np.clip(np.zeros(n, dtype=np.float64), lower, upper)
    fixed = np.abs(upper - lower) <= tolerance
    active = np.zeros(n, dtype=np.int8)
    active[fixed] = 2
    active[(~fixed) & (x <= lower + tolerance)] = -1
    active[(~fixed) & (x >= upper - tolerance)] = 1

    for iteration in range(1, max_iterations + 1):
        residual = a @ x - b
        gradient = a.T @ residual
        free = active == 0
        direction = np.zeros(n, dtype=np.float64)
        if np.any(free):
            direction[free] = np.linalg.lstsq(a[:, free], -residual, rcond=None)[0]

        if np.linalg.norm(direction, ord=np.inf) <= tolerance:
            candidates: list[tuple[float, int]] = []
            for index in np.flatnonzero(active == -1):
                if gradient[index] < -tolerance:
                    candidates.append((-gradient[index], int(index)))
            for index in np.flatnonzero(active == 1):
                if gradient[index] > tolerance:
                    candidates.append((gradient[index], int(index)))
            if not candidates:
                return x, iteration, True
            active[max(candidates)[1]] = 0
            continue

        alpha = 1.0
        blocker = -1
        blocker_side = 0
        for index in np.flatnonzero(free):
            if direction[index] > tolerance:
                candidate = (upper[index] - x[index]) / direction[index]
                side = 1
            elif direction[index] < -tolerance:
                candidate = (lower[index] - x[index]) / direction[index]
                side = -1
            else:
                continue
            if candidate < alpha:
                alpha = max(0.0, float(candidate))
                blocker = int(index)
                blocker_side = side
        x = x + alpha * direction
        if blocker >= 0 and alpha < 1.0 - tolerance:
            x[blocker] = upper[blocker] if blocker_side == 1 else lower[blocker]
            active[blocker] = blocker_side

    return x, max_iterations, False


def _null_space(constraints: np.ndarray, tolerance: float) -> np.ndarray:
    n = constraints.shape[1]
    if constraints.shape[0] == 0:
        return np.eye(n, dtype=np.float64)
    _, singular_values, vh = np.linalg.svd(constraints, full_matrices=True)
    scale = singular_values[0] if singular_values.size else 0.0
    threshold = tolerance * max(constraints.shape) * max(1.0, float(scale))
    rank = int(np.count_nonzero(singular_values > threshold))
    return vh[rank:, :].T.copy()


def _equality_inequality_qp(
    hessian: np.ndarray,
    linear: np.ndarray,
    equality: np.ndarray,
    inequality: np.ndarray,
    inequality_upper: np.ndarray,
    initial: np.ndarray,
    *,
    config: BimanualMoveLConfig,
) -> tuple[np.ndarray, int, float, bool]:
    """Primal active-set QP solve from a fully feasible point."""

    n = initial.size
    x = initial.copy()
    active = inequality @ x >= inequality_upper - config.bound_tolerance
    stationarity = math.inf

    for iteration in range(1, config.max_iterations + 1):
        active_indices = np.flatnonzero(active)
        constraints = np.vstack((equality, inequality[active_indices]))
        null = _null_space(constraints, config.stationarity_tolerance)
        gradient = hessian @ x - linear

        direction = np.zeros(n, dtype=np.float64)
        if null.shape[1]:
            reduced_hessian = null.T @ hessian @ null
            reduced_gradient = null.T @ gradient
            reduced_step = np.linalg.lstsq(
                reduced_hessian, -reduced_gradient, rcond=None
            )[0]
            direction = null @ reduced_step
            stationarity = float(np.linalg.norm(reduced_gradient, ord=np.inf))
        else:
            stationarity = 0.0

        if np.linalg.norm(direction, ord=np.inf) <= config.stationarity_tolerance:
            if active_indices.size:
                multipliers = np.linalg.lstsq(constraints.T, -gradient, rcond=None)[0]
                inequality_multipliers = multipliers[equality.shape[0] :]
                releasable = [
                    (float(-multiplier), int(index))
                    for index, multiplier in zip(
                        active_indices, inequality_multipliers, strict=True
                    )
                    if multiplier < -config.stationarity_tolerance
                ]
                if releasable:
                    _, index = max(releasable)
                    active[index] = False
                    continue
            return x, iteration, stationarity, True

        alpha = 1.0
        blocker = -1
        directional_rates = inequality @ direction
        slacks = inequality_upper - inequality @ x
        for index in np.flatnonzero(~active):
            if directional_rates[index] <= config.bound_tolerance:
                continue
            candidate = slacks[index] / directional_rates[index]
            if candidate < alpha:
                alpha = max(0.0, float(candidate))
                blocker = int(index)
        x = x + alpha * direction
        if blocker >= 0 and alpha < 1.0 - config.bound_tolerance:
            # Correct the roundoff component normal to the newly active plane.
            row = inequality[blocker]
            row_norm_squared = float(row @ row)
            if row_norm_squared > 0.0:
                x -= row * (
                    (float(row @ x) - inequality_upper[blocker])
                    / row_norm_squared
                )
            active[blocker] = True

    return x, config.max_iterations, stationarity, False


def _phase_one_inequalities(
    equality: np.ndarray,
    target: np.ndarray,
    user_inequality: np.ndarray,
    user_upper: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    equality_box_initial: np.ndarray,
    *,
    config: BimanualMoveLConfig,
) -> tuple[np.ndarray, int, float, bool]:
    """Minimize a shared nonnegative violation slack while preserving E/boxes."""

    n = lower.size
    box_matrix, box_upper = _box_inequalities(lower, upper)
    # User rows are relaxed by t. Boxes and t >= 0 remain hard.
    phase_matrix = np.vstack(
        (
            np.column_stack((user_inequality, -np.ones(user_inequality.shape[0]))),
            np.column_stack((box_matrix, np.zeros(box_matrix.shape[0]))),
            np.concatenate((np.zeros(n), [-1.0]))[None, :],
        )
    )
    phase_upper = np.concatenate((user_upper, box_upper, [0.0]))
    phase_equality = np.column_stack((equality, np.zeros(equality.shape[0])))
    violation = float(
        np.max(user_inequality @ equality_box_initial - user_upper, initial=0.0)
    )
    phase_initial = np.concatenate((equality_box_initial, [max(0.0, violation) + 1.0]))
    phase_hessian = np.zeros((n + 1, n + 1), dtype=np.float64)
    phase_hessian[-1, -1] = 1.0
    phase_linear = np.zeros(n + 1, dtype=np.float64)

    candidate, iterations, _, converged = _equality_inequality_qp(
        phase_hessian,
        phase_linear,
        phase_equality,
        phase_matrix,
        phase_upper,
        phase_initial,
        config=config,
    )
    remaining_violation = max(
        0.0,
        float(np.max(user_inequality @ candidate[:-1] - user_upper, initial=0.0)),
        float(candidate[-1]),
    )
    return candidate[:-1], iterations, remaining_violation, converged


def solve_bimanual_movel(
    right_jacobian: Sequence[Sequence[float]],
    right_desired_twist: Sequence[float],
    left_jacobian: Sequence[Sequence[float]],
    left_desired_twist: Sequence[float],
    previous_qdot: Sequence[float],
    velocity_bounds: VelocityBounds,
    *,
    position_derived_bounds: VelocityBounds | None = None,
    acceleration_derived_bounds: VelocityBounds | None = None,
    additional_bounds: Sequence[VelocityBounds] = (),
    linear_velocity_constraints: Sequence[LinearVelocityConstraints] = (),
    rigid_relative_constraint: RigidRelativeConstraint | None = None,
    config: BimanualMoveLConfig | None = None,
) -> BimanualMoveLResult:
    """Solve one weighted bimanual velocity QP and verify it fail-closed.

    Position- and acceleration-derived inputs are already velocity boxes; this
    core only intersects them.  It does not derive bounds from ``q``, ``dt``,
    or timestamps, keeping state interpretation outside the numerical layer.
    """

    active_config = BimanualMoveLConfig() if config is None else config
    if not isinstance(active_config, BimanualMoveLConfig):
        return _failure("invalid_config", termination="invalid_input")

    try:
        right_j = _array(right_jacobian, "right_jacobian", ndim=2)
        left_j = _array(left_jacobian, "left_jacobian", ndim=2)
        right_v = _array(right_desired_twist, "right_desired_twist", ndim=1)
        left_v = _array(left_desired_twist, "left_desired_twist", ndim=1)
        previous = _array(previous_qdot, "previous_qdot", ndim=1)
        if right_j.shape[0] != TWIST_DIM or left_j.shape[0] != TWIST_DIM:
            raise ValueError("hand jacobians must each have six rows")
        if right_j.shape != left_j.shape or right_j.shape[1] == 0:
            raise ValueError("hand jacobians must have equal non-empty shape")
        n = right_j.shape[1]
        if right_v.shape != (TWIST_DIM,) or left_v.shape != (TWIST_DIM,):
            raise ValueError("desired twists must each have shape (6,)")
        if previous.shape != (n,):
            raise ValueError("previous_qdot must match the jacobian joint count")
        if not isinstance(velocity_bounds, VelocityBounds):
            raise ValueError("velocity_bounds must be VelocityBounds")
        optional = (position_derived_bounds, acceleration_derived_bounds)
        if any(value is not None and not isinstance(value, VelocityBounds) for value in optional):
            raise ValueError("derived bounds must be VelocityBounds or None")
        bound_sets = (velocity_bounds,) + tuple(value for value in optional if value is not None)
        bound_sets += tuple(additional_bounds)
        lower, upper, labels = _intersect_bounds(bound_sets, n)
        linear_constraints = tuple(linear_velocity_constraints)
        user_inequality, user_upper, user_inequality_labels = (
            _compile_linear_inequalities(linear_constraints, n)
        )
        if rigid_relative_constraint is not None:
            if not isinstance(rigid_relative_constraint, RigidRelativeConstraint):
                raise ValueError("rigid_relative_constraint has invalid type")
            equality = rigid_relative_constraint.jacobian
            target = rigid_relative_constraint.target_velocity
            if equality.shape[1] != n:
                raise ValueError("relative constraint must match the joint count")
        else:
            equality = np.zeros((0, n), dtype=np.float64)
            target = np.zeros(0, dtype=np.float64)
    except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
        return _failure("invalid_input", termination="invalid_input")

    if np.any(lower > upper):
        return _failure(
            "inconsistent_velocity_bounds",
            termination="infeasible_bounds",
            lower=lower,
            upper=upper,
            labels=labels,
        )

    wr = active_config.right_leader_weight
    wl = active_config.left_follower_weight
    wd = active_config.qdot_damping_weight
    wc = active_config.qdot_continuity_weight
    hessian = wr * (right_j.T @ right_j) + wl * (left_j.T @ left_j)
    hessian += (wd + wc) * np.eye(n, dtype=np.float64)
    linear = wr * (right_j.T @ right_v) + wl * (left_j.T @ left_v) + wc * previous

    feasibility_iterations = 0
    if equality.shape[0]:
        try:
            initial, feasibility_iterations, converged = _bound_least_squares(
                equality,
                target,
                lower,
                upper,
                tolerance=min(
                    active_config.bound_tolerance,
                    active_config.equality_tolerance * 0.1,
                ),
                max_iterations=active_config.max_iterations,
            )
        except np.linalg.LinAlgError:
            return _failure(
                "numerical_failure",
                termination="feasibility_linear_algebra_failure",
                lower=lower,
                upper=upper,
                labels=labels,
            )
        equality_error = float(np.linalg.norm(equality @ initial - target, ord=np.inf))
        if not converged or equality_error > active_config.equality_tolerance:
            return _failure(
                "rigid_relative_constraint_infeasible",
                termination="infeasible_equality",
                iterations=feasibility_iterations,
                lower=lower,
                upper=upper,
                labels=labels,
                equality_residual=equality_error,
            )
    else:
        initial = np.clip(np.zeros(n, dtype=np.float64), lower, upper)

    if user_inequality.shape[0]:
        try:
            initial, phase_iterations, inequality_violation, phase_converged = (
                _phase_one_inequalities(
                    equality,
                    target,
                    user_inequality,
                    user_upper,
                    lower,
                    upper,
                    initial,
                    config=active_config,
                )
            )
        except np.linalg.LinAlgError:
            return _failure(
                "numerical_failure",
                termination="inequality_feasibility_linear_algebra_failure",
                iterations=feasibility_iterations,
                lower=lower,
                upper=upper,
                labels=labels,
            )
        feasibility_iterations += phase_iterations
        if (
            not phase_converged
            or inequality_violation > active_config.bound_tolerance
        ):
            return _failure(
                "linear_velocity_constraints_infeasible",
                termination="infeasible_linear_inequality",
                iterations=feasibility_iterations,
                lower=lower,
                upper=upper,
                labels=labels,
                inequality_violation=inequality_violation,
            )

    box_inequality, box_upper = _box_inequalities(lower, upper)
    inequality = np.vstack((user_inequality, box_inequality))
    inequality_upper = np.concatenate((user_upper, box_upper))

    try:
        qdot, qp_iterations, stationarity, converged = _equality_inequality_qp(
            hessian,
            linear,
            equality,
            inequality,
            inequality_upper,
            initial,
            config=active_config,
        )
    except np.linalg.LinAlgError:
        return _failure(
            "numerical_failure",
            termination="qp_linear_algebra_failure",
            iterations=feasibility_iterations,
            lower=lower,
            upper=upper,
            labels=labels,
        )

    iterations = feasibility_iterations + qp_iterations
    equality_error = (
        float(np.linalg.norm(equality @ qdot - target, ord=np.inf))
        if equality.shape[0]
        else 0.0
    )
    lower_error = float(np.max(lower - qdot, initial=0.0))
    upper_error = float(np.max(qdot - upper, initial=0.0))
    inequality_violation = float(
        np.max(user_inequality @ qdot - user_upper, initial=0.0)
    )
    if not converged:
        return _failure(
            "iteration_limit",
            termination="iteration_limit",
            iterations=iterations,
            lower=lower,
            upper=upper,
            labels=labels,
            equality_residual=equality_error,
            inequality_violation=inequality_violation,
        )
    if (
        not np.isfinite(qdot).all()
        or equality_error > active_config.equality_tolerance
        or lower_error > active_config.bound_tolerance
        or upper_error > active_config.bound_tolerance
        or inequality_violation > active_config.bound_tolerance
    ):
        return _failure(
            "candidate_verification_failed",
            termination="verification_failure",
            iterations=iterations,
            lower=lower,
            upper=upper,
            labels=labels,
            equality_residual=equality_error,
            inequality_violation=inequality_violation,
        )

    right_residual = right_j @ qdot - right_v
    left_residual = left_j @ qdot - left_v
    objective = 0.5 * (
        wr * float(right_residual @ right_residual)
        + wl * float(left_residual @ left_residual)
        + wd * float(qdot @ qdot)
        + wc * float((qdot - previous) @ (qdot - previous))
    )
    active_lower = tuple(
        int(i)
        for i in np.flatnonzero(qdot <= lower + active_config.bound_tolerance)
    )
    active_upper = tuple(
        int(i)
        for i in np.flatnonzero(qdot >= upper - active_config.bound_tolerance)
    )
    active_linear_constraints = tuple(
        label
        for label, value, limit in zip(
            user_inequality_labels,
            user_inequality @ qdot,
            user_upper,
            strict=True,
        )
        if value >= limit - active_config.bound_tolerance
    )
    diagnostics = BimanualMoveLDiagnostics(
        termination="optimal",
        iterations=iterations,
        objective=objective,
        right_residual_norm=float(np.linalg.norm(right_residual)),
        left_residual_norm=float(np.linalg.norm(left_residual)),
        relative_equality_residual_norm=equality_error,
        stationarity_residual_norm=stationarity,
        effective_lower=lower,
        effective_upper=upper,
        active_lower=active_lower,
        active_upper=active_upper,
        bound_labels=labels,
        linear_inequality_max_violation=inequality_violation,
        active_linear_constraints=active_linear_constraints,
    )
    return BimanualMoveLResult(True, qdot, (), diagnostics)


class BimanualMoveL:
    """Small stateless facade for callers that retain one weight profile."""

    def __init__(self, config: BimanualMoveLConfig | None = None) -> None:
        self.config = BimanualMoveLConfig() if config is None else config
        if not isinstance(self.config, BimanualMoveLConfig):
            raise ValueError("config must be BimanualMoveLConfig")

    def solve(
        self,
        right_jacobian: Sequence[Sequence[float]],
        right_desired_twist: Sequence[float],
        left_jacobian: Sequence[Sequence[float]],
        left_desired_twist: Sequence[float],
        previous_qdot: Sequence[float],
        velocity_bounds: VelocityBounds,
        **kwargs: object,
    ) -> BimanualMoveLResult:
        return solve_bimanual_movel(
            right_jacobian,
            right_desired_twist,
            left_jacobian,
            left_desired_twist,
            previous_qdot,
            velocity_bounds,
            config=self.config,
            **kwargs,
        )


__all__ = [
    "BimanualMoveL",
    "BimanualMoveLConfig",
    "BimanualMoveLDiagnostics",
    "BimanualMoveLResult",
    "LinearVelocityConstraints",
    "RigidRelativeConstraint",
    "TWIST_DIM",
    "VelocityBounds",
    "solve_bimanual_movel",
]
