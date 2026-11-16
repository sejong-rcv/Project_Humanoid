"""Optional FK/collision safety layers for command trajectories.

The PyRoki adapter intentionally does not solve IK.  A planner (IK, VLA, or
another policy) supplies the 31-axis target and this module checks that target
in the packaged PyRoki model before it reaches ``LowCmd``.  ``NoSafetyLayer``
is available for experiments that explicitly disable this optional layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, Sequence

import numpy as np

from ..core.joints import JOINT_COUNT
from ..robot_spec.limits import JOINT_POSITION_MAX, JOINT_POSITION_MIN


class SafetyViolation(RuntimeError):
    """A command failed a configured safety-layer check."""


@dataclass(frozen=True)
class SafetyReport:
    accepted: bool
    reasons: tuple[str, ...] = ()
    min_collision_distance_m: float | None = None
    boundary_recoverable: bool = False

    def __post_init__(self) -> None:
        if type(self.accepted) is not bool:
            raise ValueError("accepted must be bool")
        reasons = tuple(str(reason) for reason in self.reasons)
        if any(not reason for reason in reasons):
            raise ValueError("safety reasons must be non-empty strings")
        object.__setattr__(self, "reasons", reasons)
        if type(self.boundary_recoverable) is not bool:
            raise ValueError("boundary_recoverable must be bool")
        if self.min_collision_distance_m is not None:
            distance = float(self.min_collision_distance_m)
            if math.isnan(distance):
                raise ValueError("collision distance cannot be NaN")
            object.__setattr__(self, "min_collision_distance_m", distance)


class SafetyLayer(Protocol):
    """Small protocol consumed by :class:`igris_core.core.robot.Motion`."""

    def warmup(self, q_sdk: Sequence[float]) -> SafetyReport: ...

    def check(self, q_sdk: Sequence[float]) -> SafetyReport: ...

    def validate(self, q_sdk: Sequence[float]) -> SafetyReport: ...


class NoSafetyLayer:
    """Explicit no-op for experiments that disable the optional layer.

    Manufacturer scalar and pairwise command preflight checks are owned by
    :mod:`igris_core.core.robot` and still run when this layer is selected.
    """

    def __init__(self) -> None:
        self.last_report = SafetyReport(True)

    def warmup(self, q_sdk: Sequence[float]) -> SafetyReport:
        return self._accept()

    def check(self, q_sdk: Sequence[float]) -> SafetyReport:
        return self._accept()

    def validate(self, q_sdk: Sequence[float]) -> SafetyReport:
        return self._accept()

    def _accept(self) -> SafetyReport:
        self.last_report = SafetyReport(True)
        return self.last_report


class JointLimitSafetyLayer:
    """Fast SDK-neutral position-limit check used by every motion session."""

    def __init__(
        self,
        *,
        lower: Sequence[float] = JOINT_POSITION_MIN,
        upper: Sequence[float] = JOINT_POSITION_MAX,
        tolerance_rad: float = 1.0e-9,
    ) -> None:
        self.lower = _vector(lower, "lower")
        self.upper = _vector(upper, "upper")
        tolerance = float(tolerance_rad)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tolerance_rad must be finite and non-negative")
        self.tolerance_rad = tolerance
        if np.any(self.lower >= self.upper):
            raise ValueError("lower limits must be below upper limits")
        self.last_report = SafetyReport(True)

    def warmup(
        self,
        q_sdk: Sequence[float],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> SafetyReport:
        return self.validate(q_sdk, active_axes=active_axes)

    def check(
        self,
        q_sdk: Sequence[float],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> SafetyReport:
        try:
            q = _vector(q_sdk, "q_sdk")
        except ValueError as exc:
            return SafetyReport(False, (str(exc),))
        if active_axes is None:
            active = np.ones(JOINT_COUNT, dtype=bool)
        else:
            active = np.zeros(JOINT_COUNT, dtype=bool)
            try:
                indices = [int(axis) for axis in active_axes]
            except (TypeError, ValueError) as exc:
                return SafetyReport(False, ("active_axes must contain SDK indices",))
            if any(axis < 0 or axis >= JOINT_COUNT for axis in indices):
                return SafetyReport(False, ("active_axes must contain SDK indices",))
            active[indices] = True
        below = np.flatnonzero(active & (q < self.lower - self.tolerance_rad))
        above = np.flatnonzero(active & (q > self.upper + self.tolerance_rad))
        reasons = tuple(
            [f"joint_{int(index)}_below_limit" for index in below]
            + [f"joint_{int(index)}_above_limit" for index in above]
        )
        return SafetyReport(not reasons, reasons)

    def validate(
        self,
        q_sdk: Sequence[float],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> SafetyReport:
        report = self.check(q_sdk, active_axes=active_axes)
        self.last_report = report
        if not report.accepted:
            raise SafetyViolation("joint-limit safety rejected target: " + ", ".join(report.reasons))
        return report


def _vector(values: Sequence[float], label: str) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {JOINT_COUNT} finite values") from exc
    if raw.dtype.kind == "b":
        raise ValueError(f"{label} must contain {JOINT_COUNT} finite values")
    try:
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {JOINT_COUNT} finite values") from exc
    if result.shape != (JOINT_COUNT,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {JOINT_COUNT} finite values")
    return np.array(result, dtype=np.float64, copy=True)


class PyRokiSafetyLayer(JointLimitSafetyLayer):
    """Check joint limits and FK self-collision with the packaged PyRoki model.

    PyRoki is imported lazily so importing or using ``igris_core`` in the
    manufacturer's SDK-only environment remains possible.  Creating this
    layer is an explicit choice in configuration or code.
    """

    def __init__(
        self,
        *,
        collision_margin_m: float = 0.005,
        solver=None,
        tolerance_rad: float = 1.0e-9,
    ) -> None:
        super().__init__(tolerance_rad=tolerance_rad)
        margin = float(collision_margin_m)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("collision_margin_m must be finite and non-negative")
        self.collision_margin_m = margin
        if solver is None:
            try:
                from igris_pyroki import BimanualIK
            except Exception as exc:  # pragma: no cover - depends on optional install
                raise RuntimeError(
                    "safety='pyroki' requires the igris-pyroki package and its "
                    "JAX/PyRoki dependencies in the active Python environment"
                ) from exc
            try:
                solver = BimanualIK()
            except Exception as exc:  # pragma: no cover - depends on optional install
                raise RuntimeError("PyRoki safety model could not be initialized") from exc
        self.solver = solver
        try:
            lower, upper = solver.sdk_limits
            self.lower = _vector(lower, "PyRoki lower limits")
            self.upper = _vector(upper, "PyRoki upper limits")
        except Exception as exc:
            raise RuntimeError("PyRoki solver does not expose 31-axis SDK limits") from exc

        self.last_report = SafetyReport(True)
        self._warmed = False

    def _collision_distance(self, q_sdk: np.ndarray) -> float:
        try:
            q_pyroki = self.solver.to_pyroki(q_sdk)
            fk = np.asarray(self.solver.robot.forward_kinematics(q_pyroki), dtype=np.float64)
            if not np.isfinite(fk).all():
                raise SafetyViolation("PyRoki FK returned non-finite transforms")
            distances = np.asarray(
                self.solver.collision.compute_self_collision_distance(
                    self.solver.robot, q_pyroki
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            raise SafetyViolation("PyRoki FK/collision evaluation failed") from exc
        if distances.size == 0:
            return math.inf
        if not np.isfinite(distances).all():
            raise SafetyViolation("PyRoki FK/collision evaluation returned non-finite distance")
        return float(np.min(distances))

    def check(
        self,
        q_sdk: Sequence[float],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> SafetyReport:
        base = super().check(q_sdk, active_axes=active_axes)
        if not base.accepted:
            return base
        q = _vector(q_sdk, "q_sdk")
        try:
            minimum = self._collision_distance(q)
        except SafetyViolation as exc:
            return SafetyReport(False, (str(exc),))
        reasons = () if minimum >= self.collision_margin_m else ("pyroki_self_collision_margin",)
        return SafetyReport(
            not reasons,
            reasons,
            minimum,
            boundary_recoverable=bool(reasons),
        )

    def warmup(
        self,
        q_sdk: Sequence[float],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> SafetyReport:
        report = self.validate(q_sdk, active_axes=active_axes)
        self._warmed = True
        return report

    def validate(
        self,
        q_sdk: Sequence[float],
        *,
        active_axes: Sequence[int] | None = None,
    ) -> SafetyReport:
        report = self.check(q_sdk, active_axes=active_axes)
        self.last_report = report
        if not report.accepted:
            detail = ", ".join(report.reasons)
            if report.min_collision_distance_m is not None:
                detail += f" (min_distance={report.min_collision_distance_m:.6f} m)"
            raise SafetyViolation("PyRoki safety rejected target: " + detail)
        return report


def make_safety_layer(
    name: str,
    *,
    collision_margin_m: float = 0.005,
) -> SafetyLayer:
    """Build ``none``, ``limits`` or ``pyroki`` without eager PyRoki import."""

    if not isinstance(name, str):
        raise TypeError("safety layer name must be a string")
    selected = name.strip().lower()
    if selected in {"limits", "joint_limits"}:
        return JointLimitSafetyLayer()
    if selected == "pyroki":
        return PyRokiSafetyLayer(collision_margin_m=collision_margin_m)
    if selected == "none":
        return NoSafetyLayer()
    raise ValueError("safety must be 'none', 'limits' or 'pyroki'")


__all__ = [
    "JointLimitSafetyLayer",
    "NoSafetyLayer",
    "PyRokiSafetyLayer",
    "SafetyLayer",
    "SafetyReport",
    "SafetyViolation",
    "make_safety_layer",
]
