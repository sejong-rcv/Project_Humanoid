from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Iterable

from .models import MotionDirection


class CalibrationRequiredError(RuntimeError):
    pass


def make_free_motion_sweep(
    minimum_position: float,
    maximum_position: float,
    speed_rad_s: float,
    control_dt: float,
    cycles: int = 2,
) -> list[tuple[float, float, MotionDirection]]:
    """Generate an inert, reviewable close/open calibration waypoint plan."""

    if minimum_position >= maximum_position:
        raise ValueError("minimum position must be below maximum position")
    if speed_rad_s <= 0 or control_dt <= 0 or cycles < 1:
        raise ValueError("speed, dt, and cycles must be positive")
    step = speed_rad_s * control_dt
    result: list[tuple[float, float, MotionDirection]] = []
    timestamp = 0.0
    position = minimum_position
    for _ in range(cycles):
        while position < maximum_position:
            result.append((timestamp, position, MotionDirection.CLOSE))
            timestamp += control_dt
            position = min(position + step, maximum_position)
        while position > minimum_position:
            result.append((timestamp, position, MotionDirection.OPEN))
            timestamp += control_dt
            position = max(position - step, minimum_position)
    result.append((timestamp, minimum_position, MotionDirection.STATIONARY))
    return result


@dataclass
class DirectionalLinearCalibration:
    kt_eff_Nm_per_A: float | None = None
    bias_Nm: float = 0.0

    @property
    def calibrated(self) -> bool:
        return self.kt_eff_Nm_per_A is not None

    def evaluate(self, current_A: float) -> float:
        if not self.calibrated:
            raise CalibrationRequiredError(
                "current-to-torque calibration is missing; collect known-load data"
            )
        return float(self.kt_eff_Nm_per_A) * current_A + self.bias_Nm


@dataclass
class TorqueCalibrationModel:
    positive: DirectionalLinearCalibration = field(
        default_factory=DirectionalLinearCalibration
    )
    negative: DirectionalLinearCalibration = field(
        default_factory=DirectionalLinearCalibration
    )
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def calibrated(self) -> bool:
        return self.positive.calibrated and self.negative.calibrated

    def evaluate(self, current_A: float, direction: MotionDirection) -> float:
        branch = self.negative if direction is MotionDirection.OPEN else self.positive
        return branch.evaluate(current_A)

    @classmethod
    def fit(
        cls, samples: Iterable[tuple[float, float, MotionDirection]]
    ) -> "TorqueCalibrationModel":
        grouped: dict[str, list[tuple[float, float]]] = {"positive": [], "negative": []}
        for current_A, known_torque_Nm, direction in samples:
            key = "negative" if direction is MotionDirection.OPEN else "positive"
            grouped[key].append((current_A, known_torque_Nm))
        branches = {}
        for key, values in grouped.items():
            if len(values) < 2:
                raise ValueError(f"{key} direction needs at least two load samples")
            slope, intercept = _linear_fit(values)
            if not math.isfinite(slope) or abs(slope) < 1e-12:
                raise ValueError(f"{key} direction produced an invalid torque slope")
            branches[key] = DirectionalLinearCalibration(slope, intercept)
        return cls(
            positive=branches["positive"],
            negative=branches["negative"],
            metadata={"sample_count": sum(len(v) for v in grouped.values())},
        )

    def save(self, path: str | Path) -> None:
        _save_json(path, asdict(self))

    @classmethod
    def load(cls, path: str | Path) -> "TorqueCalibrationModel":
        data = _load_json(path)
        return cls(
            positive=DirectionalLinearCalibration(**data["positive"]),
            negative=DirectionalLinearCalibration(**data["negative"]),
            metadata=data.get("metadata", {}),
        )


@dataclass
class BaselineBranch:
    method: str = "lookup"
    positions: list[float] = field(default_factory=list)
    torques: list[float] = field(default_factory=list)
    coefficients: list[float] = field(default_factory=list)  # ascending powers

    def evaluate(self, position_rad: float) -> float:
        if self.method == "lookup":
            if not self.positions or len(self.positions) != len(self.torques):
                raise CalibrationRequiredError("free-motion lookup table is missing")
            return _interpolate_clamped(position_rad, self.positions, self.torques)
        if self.method == "polynomial":
            if not self.coefficients:
                raise CalibrationRequiredError("free-motion polynomial is missing")
            return sum(c * position_rad**power for power, c in enumerate(self.coefficients))
        raise ValueError(f"unsupported baseline method: {self.method}")


@dataclass
class BaselineModel:
    close: BaselineBranch = field(default_factory=BaselineBranch)
    open: BaselineBranch = field(default_factory=BaselineBranch)
    metadata: dict[str, object] = field(default_factory=dict)
    _previous_direction: MotionDirection = field(
        default=MotionDirection.CLOSE, repr=False, compare=False
    )

    @property
    def calibrated(self) -> bool:
        try:
            self.close.evaluate(0.0)
            self.open.evaluate(0.0)
        except CalibrationRequiredError:
            return False
        return True

    def evaluate(
        self,
        position_rad: float,
        velocity_rad_s: float,
        velocity_threshold: float,
        forced_direction: MotionDirection | None = None,
    ) -> float:
        if forced_direction in (MotionDirection.CLOSE, MotionDirection.OPEN):
            direction = forced_direction
        elif velocity_rad_s > velocity_threshold:
            direction = MotionDirection.CLOSE
        elif velocity_rad_s < -velocity_threshold:
            direction = MotionDirection.OPEN
        else:
            direction = self._previous_direction
        self._previous_direction = direction
        branch = self.close if direction is MotionDirection.CLOSE else self.open
        return branch.evaluate(position_rad)

    @classmethod
    def fit_lookup(
        cls,
        samples: Iterable[tuple[float, float, MotionDirection]],
        bins: int = 20,
    ) -> "BaselineModel":
        if bins < 2:
            raise ValueError("lookup calibration needs at least two bins")
        grouped = _split_direction_samples(samples)
        branches = {
            key: _fit_lookup_branch(values, bins) for key, values in grouped.items()
        }
        return cls(
            close=branches["close"],
            open=branches["open"],
            metadata={"method": "lookup", "bins": bins},
        )

    @classmethod
    def fit_polynomial(
        cls,
        samples: Iterable[tuple[float, float, MotionDirection]],
        degree: int = 2,
    ) -> "BaselineModel":
        if degree < 0 or degree > 5:
            raise ValueError("polynomial degree must be between 0 and 5")
        grouped = _split_direction_samples(samples)
        branches: dict[str, BaselineBranch] = {}
        for key, values in grouped.items():
            if len(values) < degree + 1:
                raise ValueError(f"{key} direction needs at least degree+1 samples")
            coeff = _polynomial_fit(values, degree)
            branches[key] = BaselineBranch(method="polynomial", coefficients=coeff)
        return cls(
            close=branches["close"],
            open=branches["open"],
            metadata={"method": "polynomial", "degree": degree},
        )

    def save(self, path: str | Path) -> None:
        data = {
            "close": asdict(self.close),
            "open": asdict(self.open),
            "metadata": self.metadata,
        }
        _save_json(path, data)

    @classmethod
    def load(cls, path: str | Path) -> "BaselineModel":
        data = _load_json(path)
        return cls(
            close=BaselineBranch(**data["close"]),
            open=BaselineBranch(**data["open"]),
            metadata=data.get("metadata", {}),
        )


def _split_direction_samples(
    samples: Iterable[tuple[float, float, MotionDirection]]
) -> dict[str, list[tuple[float, float]]]:
    grouped: dict[str, list[tuple[float, float]]] = {"close": [], "open": []}
    for position, torque, direction in samples:
        if direction is MotionDirection.STATIONARY:
            continue
        grouped[direction.value].append((position, torque))
    for key, values in grouped.items():
        if len(values) < 2:
            raise ValueError(f"{key} direction needs at least two free-motion samples")
    return grouped


def _fit_lookup_branch(values: list[tuple[float, float]], bins: int) -> BaselineBranch:
    values = sorted(values)
    low, high = values[0][0], values[-1][0]
    if high <= low:
        raise ValueError("free-motion positions must span a non-zero range")
    width = (high - low) / bins
    bucket_values: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for position, torque in values:
        index = min(int((position - low) / width), bins - 1)
        bucket_values[index].append((position, torque))
    positions: list[float] = []
    torques: list[float] = []
    for bucket in bucket_values:
        if bucket:
            positions.append(sum(p for p, _ in bucket) / len(bucket))
            torques.append(sum(t for _, t in bucket) / len(bucket))
    if len(positions) < 2:
        raise ValueError("lookup fit produced fewer than two populated bins")
    return BaselineBranch(method="lookup", positions=positions, torques=torques)


def _interpolate_clamped(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for index in range(1, len(xs)):
        if x <= xs[index]:
            ratio = (x - xs[index - 1]) / (xs[index] - xs[index - 1])
            return ys[index - 1] + ratio * (ys[index] - ys[index - 1])
    return ys[-1]


def _linear_fit(values: list[tuple[float, float]]) -> tuple[float, float]:
    n = len(values)
    sx = sum(x for x, _ in values)
    sy = sum(y for _, y in values)
    sxx = sum(x * x for x, _ in values)
    sxy = sum(x * y for x, y in values)
    denominator = n * sxx - sx * sx
    if abs(denominator) < 1e-15:
        raise ValueError("calibration currents must span a non-zero range")
    slope = (n * sxy - sx * sy) / denominator
    intercept = (sy - slope * sx) / n
    return slope, intercept


def _polynomial_fit(values: list[tuple[float, float]], degree: int) -> list[float]:
    size = degree + 1
    matrix = [
        [sum(x ** (row + col) for x, _ in values) for col in range(size)]
        for row in range(size)
    ]
    vector = [sum(y * x**row for x, y in values) for row in range(size)]
    return _solve_linear_system(matrix, vector)


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    n = len(vector)
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-14:
            raise ValueError("polynomial calibration is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [augmented[row][-1] for row in range(n)]


def _save_json(path: str | Path, data: dict[str, object]) -> None:
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _load_json(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)
