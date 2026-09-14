"""Immutable pelvis-frame bimanual pose trajectories for guarded robot motion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Literal, Sequence

import numpy as np

from igris_ik.geometry import HandPoses, Pose


_MAX_EXPERIMENT_VELOCITY_RAD_S = 0.30
_MAX_EXPERIMENT_ACCELERATION_RAD_S2 = 0.50
_MAX_TRANSLATION_AMPLITUDE_M = 0.10
_MAX_ORIENTATION_AMPLITUDE_RAD = math.radians(30.0)


def _finite_vector(values: Sequence[float], size: int, label: str) -> np.ndarray:
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    result.setflags(write=False)
    return result


def _positive_finite(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return result


def _unit_wxyz(values: Sequence[float], label: str) -> np.ndarray:
    result = _finite_vector(values, 4, label).copy()
    norm = float(np.linalg.norm(result))
    if norm < 1e-12:
        raise ValueError(f"{label} has zero norm")
    result /= norm
    return result


def _multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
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


def _rpy_wxyz(rpy: np.ndarray) -> np.ndarray:
    half_roll, half_pitch, half_yaw = rpy * 0.5
    cr, sr = math.cos(half_roll), math.sin(half_roll)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)
    return np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _slerp_wxyz(left: np.ndarray, right: np.ndarray, amount: float) -> np.ndarray:
    first = _unit_wxyz(left, "left quaternion")
    second = _unit_wxyz(right, "right quaternion")
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = first + amount * (second - first)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    sin_angle = math.sin(angle)
    return (
        math.sin((1.0 - amount) * angle) / sin_angle * first
        + math.sin(amount * angle) / sin_angle * second
    )


def _quintic(amount: float) -> float:
    return 6.0 * amount**5 - 15.0 * amount**4 + 10.0 * amount**3


def _out_and_back(time_s: float, duration_s: float, cycles: int) -> float:
    if time_s <= 0.0 or time_s >= duration_s:
        return 0.0
    phase = (time_s * cycles / duration_s) % 1.0
    if phase <= 0.5:
        return _quintic(2.0 * phase)
    return _quintic(2.0 * (1.0 - phase))


def _closed_phase(time_s: float, duration_s: float, cycles: int) -> float:
    """Return a smooth 0..2pi phase with zero derivatives at cycle boundaries."""
    if time_s <= 0.0 or time_s >= duration_s:
        return 0.0
    cycle_position = time_s * cycles / duration_s
    nearest_boundary = round(cycle_position)
    if math.isclose(cycle_position, nearest_boundary, abs_tol=1e-12):
        return 0.0
    local_phase = cycle_position - math.floor(cycle_position)
    return 2.0 * math.pi * _quintic(local_phase)


def _bounded_amplitude(value: float, maximum: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or result > maximum:
        unit_limit = f"{maximum:.2f} m" if maximum <= 0.10 else "30 deg"
        raise ValueError(f"{label} must be finite, nonnegative, and no greater than {unit_limit}")
    return result


def _bounded_vector(
    values: Sequence[float], maximum: float, label: str
) -> np.ndarray:
    result = _finite_vector(values, 3, label)
    if np.any(np.abs(result) > maximum):
        unit_limit = "0.10 m" if maximum == _MAX_TRANSLATION_AMPLITUDE_M else "30 deg"
        raise ValueError(f"{label} must not exceed {unit_limit}")
    return result


def _axis_vector(axis: str, amplitude: float, names: tuple[str, str, str]) -> np.ndarray:
    if axis not in names:
        raise ValueError(f"axis must be one of {names}")
    result = np.zeros(3, dtype=np.float64)
    result[names.index(axis)] = amplitude
    return result


class ProfileKind(str, Enum):
    TRANSLATION = "translation"
    ORIENTATION = "orientation"
    CIRCLE = "circle"
    FIGURE_EIGHT = "figure_eight"
    LISSAJOUS_6DOF = "lissajous_6dof"


@dataclass(frozen=True)
class BimanualPoseSample:
    time_s: float
    left: Pose
    right: Pose

    def __post_init__(self) -> None:
        time_s = float(self.time_s)
        if not math.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and nonnegative")
        if not isinstance(self.left, Pose):
            raise ValueError("left must be a Pose")
        if not isinstance(self.right, Pose):
            raise ValueError("right must be a Pose")
        object.__setattr__(self, "time_s", time_s)


@dataclass(frozen=True)
class BimanualPoseTrajectory:
    rate_hz: float
    samples: tuple[BimanualPoseSample, ...]

    def __post_init__(self) -> None:
        rate_hz = _positive_finite(self.rate_hz, "rate_hz")
        samples = tuple(self.samples)
        if not samples or not all(isinstance(value, BimanualPoseSample) for value in samples):
            raise ValueError("samples must contain BimanualPoseSample values")
        times = tuple(value.time_s for value in samples)
        if any(right <= left for left, right in zip(times, times[1:])):
            raise ValueError("sample times must be strictly increasing")
        object.__setattr__(self, "rate_hz", rate_hz)
        object.__setattr__(self, "samples", samples)


@dataclass(frozen=True)
class TrajectoryLimits:
    max_joint_velocity_rad_s: float = 0.10
    max_joint_acceleration_rad_s2: float = 0.50
    max_position_residual_m: float = 0.005
    max_orientation_residual_rad: float = 0.05
    # Width of the planner's post-solve arm filter. Consecutive cuRobo solutions differ by a
    # few mrad of null-space chatter, which a second difference divides by dt^2; 0.0 disables
    # the filter and plans the raw solver output.
    smoothing_window_s: float = 0.05

    def __post_init__(self) -> None:
        velocity = _positive_finite(
            self.max_joint_velocity_rad_s, "max_joint_velocity_rad_s"
        )
        acceleration = _positive_finite(
            self.max_joint_acceleration_rad_s2, "max_joint_acceleration_rad_s2"
        )
        position = _positive_finite(
            self.max_position_residual_m, "max_position_residual_m"
        )
        orientation = _positive_finite(
            self.max_orientation_residual_rad, "max_orientation_residual_rad"
        )
        if velocity > _MAX_EXPERIMENT_VELOCITY_RAD_S:
            raise ValueError("max_joint_velocity_rad_s exceeds velocity safety limit")
        if acceleration > _MAX_EXPERIMENT_ACCELERATION_RAD_S2:
            raise ValueError(
                "max_joint_acceleration_rad_s2 exceeds acceleration safety limit"
            )
        smoothing = float(self.smoothing_window_s)
        if not math.isfinite(smoothing) or smoothing < 0.0:
            raise ValueError("smoothing_window_s must be finite and nonnegative")
        object.__setattr__(self, "max_joint_velocity_rad_s", velocity)
        object.__setattr__(self, "max_joint_acceleration_rad_s2", acceleration)
        object.__setattr__(self, "max_position_residual_m", position)
        object.__setattr__(self, "max_orientation_residual_rad", orientation)
        object.__setattr__(self, "smoothing_window_s", smoothing)


@dataclass(frozen=True)
class ProfileSpec:
    kind: ProfileKind
    duration_s: float
    cycles: int
    left_position_amplitude_m: np.ndarray
    right_position_amplitude_m: np.ndarray
    left_rpy_amplitude_rad: np.ndarray
    right_rpy_amplitude_rad: np.ndarray
    phase_offset_rad: float = 0.0

    def __post_init__(self) -> None:
        try:
            kind = ProfileKind(self.kind)
        except (TypeError, ValueError) as exc:
            raise ValueError("kind must be a supported ProfileKind") from exc
        duration_s = _positive_finite(self.duration_s, "duration_s")
        if isinstance(self.cycles, bool) or not isinstance(self.cycles, int) or self.cycles < 1:
            raise ValueError("cycles must be a positive integer")
        phase_offset = float(self.phase_offset_rad)
        if not math.isfinite(phase_offset):
            raise ValueError("phase_offset_rad must be finite")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "duration_s", duration_s)
        object.__setattr__(
            self,
            "left_position_amplitude_m",
            _finite_vector(self.left_position_amplitude_m, 3, "left position amplitude"),
        )
        object.__setattr__(
            self,
            "right_position_amplitude_m",
            _finite_vector(self.right_position_amplitude_m, 3, "right position amplitude"),
        )
        object.__setattr__(
            self,
            "left_rpy_amplitude_rad",
            _finite_vector(self.left_rpy_amplitude_rad, 3, "left RPY amplitude"),
        )
        object.__setattr__(
            self,
            "right_rpy_amplitude_rad",
            _finite_vector(self.right_rpy_amplitude_rad, 3, "right RPY amplitude"),
        )
        object.__setattr__(self, "phase_offset_rad", phase_offset)

    @classmethod
    def translation(
        cls,
        *,
        left_delta_m: Sequence[float],
        right_delta_m: Sequence[float],
        duration_s: float,
        cycles: int,
    ) -> "ProfileSpec":
        return cls(
            kind=ProfileKind.TRANSLATION,
            duration_s=duration_s,
            cycles=cycles,
            left_position_amplitude_m=np.asarray(left_delta_m),
            right_position_amplitude_m=np.asarray(right_delta_m),
            left_rpy_amplitude_rad=np.zeros(3),
            right_rpy_amplitude_rad=np.zeros(3),
        )

    @classmethod
    def symmetric_translation(
        cls,
        *,
        axis: Literal["x", "y", "z"],
        amplitude_m: float,
        duration_s: float,
        cycles: int,
    ) -> "ProfileSpec":
        amplitude = _bounded_amplitude(
            amplitude_m, _MAX_TRANSLATION_AMPLITUDE_M, "amplitude_m"
        )
        delta = _axis_vector(axis, amplitude, ("x", "y", "z"))
        return cls.translation(
            left_delta_m=delta,
            right_delta_m=delta,
            duration_s=duration_s,
            cycles=cycles,
        )

    @classmethod
    def outward_inward(
        cls, *, amplitude_m: float, duration_s: float, cycles: int
    ) -> "ProfileSpec":
        amplitude = _bounded_amplitude(
            amplitude_m, _MAX_TRANSLATION_AMPLITUDE_M, "amplitude_m"
        )
        return cls.translation(
            left_delta_m=(0.0, amplitude, 0.0),
            right_delta_m=(0.0, -amplitude, 0.0),
            duration_s=duration_s,
            cycles=cycles,
        )

    @classmethod
    def opposed_translation(
        cls,
        *,
        axis: Literal["x", "y", "z"],
        amplitude_m: float,
        duration_s: float,
        cycles: int,
    ) -> "ProfileSpec":
        amplitude = _bounded_amplitude(
            amplitude_m, _MAX_TRANSLATION_AMPLITUDE_M, "amplitude_m"
        )
        delta = _axis_vector(axis, amplitude, ("x", "y", "z"))
        return cls.translation(
            left_delta_m=delta,
            right_delta_m=-delta,
            duration_s=duration_s,
            cycles=cycles,
        )

    @classmethod
    def symmetric_orientation(
        cls,
        *,
        axis: Literal["roll", "pitch", "yaw"],
        amplitude_rad: float,
        duration_s: float,
        cycles: int,
    ) -> "ProfileSpec":
        amplitude = _bounded_amplitude(
            amplitude_rad, _MAX_ORIENTATION_AMPLITUDE_RAD, "amplitude_rad"
        )
        delta = _axis_vector(axis, amplitude, ("roll", "pitch", "yaw"))
        return cls(
            kind=ProfileKind.ORIENTATION,
            duration_s=duration_s,
            cycles=cycles,
            left_position_amplitude_m=np.zeros(3),
            right_position_amplitude_m=np.zeros(3),
            left_rpy_amplitude_rad=delta,
            right_rpy_amplitude_rad=delta,
        )

    @classmethod
    def opposed_orientation(
        cls,
        *,
        axis: Literal["roll", "pitch", "yaw"],
        amplitude_rad: float,
        duration_s: float,
        cycles: int,
    ) -> "ProfileSpec":
        amplitude = _bounded_amplitude(
            amplitude_rad, _MAX_ORIENTATION_AMPLITUDE_RAD, "amplitude_rad"
        )
        delta = _axis_vector(axis, amplitude, ("roll", "pitch", "yaw"))
        return cls(
            kind=ProfileKind.ORIENTATION,
            duration_s=duration_s,
            cycles=cycles,
            left_position_amplitude_m=np.zeros(3),
            right_position_amplitude_m=np.zeros(3),
            left_rpy_amplitude_rad=delta,
            right_rpy_amplitude_rad=-delta,
        )

    @classmethod
    def mirror_circle(
        cls, *, radius_m: float, duration_s: float, cycles: int
    ) -> "ProfileSpec":
        radius = _bounded_amplitude(
            radius_m, _MAX_TRANSLATION_AMPLITUDE_M / 2.0, "radius_m"
        )
        if radius == 0.0:
            raise ValueError("radius_m must be positive")
        amplitude = np.asarray([radius, 0.0, radius])
        return cls(
            kind=ProfileKind.CIRCLE,
            duration_s=duration_s,
            cycles=cycles,
            left_position_amplitude_m=amplitude,
            right_position_amplitude_m=amplitude,
            left_rpy_amplitude_rad=np.zeros(3),
            right_rpy_amplitude_rad=np.zeros(3),
        )

    @classmethod
    def phase_opposed_circle(
        cls, *, radius_m: float, duration_s: float, cycles: int
    ) -> "ProfileSpec":
        base = cls.mirror_circle(
            radius_m=radius_m, duration_s=duration_s, cycles=cycles
        )
        return cls(
            kind=base.kind,
            duration_s=base.duration_s,
            cycles=base.cycles,
            left_position_amplitude_m=base.left_position_amplitude_m,
            right_position_amplitude_m=base.right_position_amplitude_m,
            left_rpy_amplitude_rad=base.left_rpy_amplitude_rad,
            right_rpy_amplitude_rad=base.right_rpy_amplitude_rad,
            phase_offset_rad=math.pi,
        )

    @classmethod
    def figure_eight(
        cls,
        *,
        amplitude_m: tuple[float, float],
        orientation_amplitude_rad: float,
        duration_s: float,
        cycles: int,
    ) -> "ProfileSpec":
        try:
            first, second = (float(value) for value in amplitude_m)
        except (TypeError, ValueError) as exc:
            raise ValueError("amplitude_m must contain two finite values") from exc
        for value in (first, second):
            _bounded_amplitude(
                abs(value), _MAX_TRANSLATION_AMPLITUDE_M, "amplitude_m"
            )
        orientation = _bounded_amplitude(
            abs(orientation_amplitude_rad),
            _MAX_ORIENTATION_AMPLITUDE_RAD,
            "orientation_amplitude_rad",
        )
        position = np.asarray([first, 0.0, second])
        rpy = np.asarray([0.0, 0.0, math.copysign(orientation, orientation_amplitude_rad)])
        return cls(
            kind=ProfileKind.FIGURE_EIGHT,
            duration_s=duration_s,
            cycles=cycles,
            left_position_amplitude_m=position,
            right_position_amplitude_m=position,
            left_rpy_amplitude_rad=rpy,
            right_rpy_amplitude_rad=-rpy,
        )

    @classmethod
    def lissajous_6dof(
        cls,
        *,
        position_amplitude_m: tuple[float, float, float],
        rpy_amplitude_rad: tuple[float, float, float],
        duration_s: float,
        cycles: int,
    ) -> "ProfileSpec":
        position = _bounded_vector(
            position_amplitude_m,
            _MAX_TRANSLATION_AMPLITUDE_M,
            "position_amplitude_m",
        )
        rpy = _bounded_vector(
            rpy_amplitude_rad,
            _MAX_ORIENTATION_AMPLITUDE_RAD,
            "rpy_amplitude_rad",
        )
        return cls(
            kind=ProfileKind.LISSAJOUS_6DOF,
            duration_s=duration_s,
            cycles=cycles,
            left_position_amplitude_m=position,
            right_position_amplitude_m=position,
            left_rpy_amplitude_rad=rpy,
            right_rpy_amplitude_rad=-rpy,
        )


def _sample_pose(
    capture: Pose,
    position_amplitude: np.ndarray,
    rpy_amplitude: np.ndarray,
    amount: float,
) -> Pose:
    target_wxyz = _multiply_wxyz(_rpy_wxyz(rpy_amplitude), capture.wxyz)
    return Pose(
        capture.position + amount * position_amplitude,
        _slerp_wxyz(capture.wxyz, target_wxyz, amount),
    )


def _periodic_components(
    spec: ProfileSpec, phase: float, *, right: bool
) -> tuple[np.ndarray, np.ndarray]:
    position_amplitude = (
        spec.right_position_amplitude_m if right else spec.left_position_amplitude_m
    )
    rpy_amplitude = (
        spec.right_rpy_amplitude_rad if right else spec.left_rpy_amplitude_rad
    )
    offset = spec.phase_offset_rad if right else 0.0
    angle = phase + offset
    if spec.kind is ProfileKind.CIRCLE:
        position = np.asarray(
            [
                position_amplitude[0]
                * (math.sin(angle) - math.sin(offset)),
                0.0,
                position_amplitude[2]
                * (math.cos(offset) - math.cos(angle)),
            ]
        )
        return position, np.zeros(3)
    if spec.kind is ProfileKind.FIGURE_EIGHT:
        position = np.asarray(
            [
                position_amplitude[0] * math.sin(angle),
                0.0,
                position_amplitude[2] * math.sin(2.0 * angle),
            ]
        )
        return position, rpy_amplitude * math.sin(angle)
    if spec.kind is ProfileKind.LISSAJOUS_6DOF:
        position = position_amplitude * np.sin(
            np.asarray([angle, 2.0 * angle, 3.0 * angle])
        )
        rpy = rpy_amplitude * np.sin(
            np.asarray([2.0 * angle, 3.0 * angle, 4.0 * angle])
        )
        return position, rpy
    raise ValueError(f"unsupported periodic profile kind: {spec.kind.value}")


def _sample_periodic_pose(
    capture: Pose, position: np.ndarray, rpy: np.ndarray
) -> Pose:
    return Pose(
        capture.position + position,
        _multiply_wxyz(_rpy_wxyz(rpy), capture.wxyz),
    )


def generate_profile(
    capture: HandPoses,
    spec: ProfileSpec,
    *,
    rate_hz: float = 100.0,
) -> BimanualPoseTrajectory:
    """Sample a quintic out-and-back profile including both exact endpoints."""
    if not isinstance(capture, HandPoses):
        raise ValueError("capture must be a HandPoses value")
    if not isinstance(spec, ProfileSpec):
        raise ValueError("spec must be a ProfileSpec value")
    rate = _positive_finite(rate_hz, "rate_hz")
    interval_count = max(1, int(round(spec.duration_s * rate)))
    times = np.linspace(0.0, spec.duration_s, interval_count + 1)
    samples = []
    for time_s in times:
        timestamp = float(time_s)
        amount = _out_and_back(timestamp, spec.duration_s, spec.cycles)
        if spec.kind in (ProfileKind.TRANSLATION, ProfileKind.ORIENTATION):
            left = _sample_pose(
                capture.left,
                spec.left_position_amplitude_m,
                spec.left_rpy_amplitude_rad,
                amount,
            )
            right = _sample_pose(
                capture.right,
                spec.right_position_amplitude_m,
                spec.right_rpy_amplitude_rad,
                amount,
            )
        else:
            phase = _closed_phase(timestamp, spec.duration_s, spec.cycles)
            left_position, left_rpy = _periodic_components(spec, phase, right=False)
            right_position, right_rpy = _periodic_components(spec, phase, right=True)
            left = _sample_periodic_pose(capture.left, left_position, left_rpy)
            right = _sample_periodic_pose(capture.right, right_position, right_rpy)
        samples.append(
            BimanualPoseSample(
                time_s=timestamp,
                left=left,
                right=right,
            )
        )
    return BimanualPoseTrajectory(rate_hz=interval_count / spec.duration_s, samples=tuple(samples))


def generate_move_l(capture: HandPoses, goal: HandPoses, *, duration_s: float,
                    rate_hz: float = 100.0) -> BimanualPoseTrajectory:
    """One-way straight hand paths and shortest-arc SLERP, with quintic timing."""
    duration = _positive_finite(duration_s, "duration_s")
    rate = _positive_finite(rate_hz, "rate_hz")
    if not isinstance(capture, HandPoses) or not isinstance(goal, HandPoses):
        raise ValueError("capture and goal must be HandPoses")
    intervals = max(2, math.ceil(duration * rate))
    samples = []
    for index in range(intervals + 1):
        amount = _quintic(index / intervals)
        hands = [Pose(a.position + amount * (b.position - a.position),
                      _slerp_wxyz(a.wxyz, b.wxyz, amount))
                 for a, b in ((capture.left, goal.left), (capture.right, goal.right))]
        samples.append(BimanualPoseSample(index / rate, *hands))
    return BimanualPoseTrajectory(rate, tuple(samples))


__all__ = [
    "BimanualPoseSample",
    "BimanualPoseTrajectory",
    "ProfileKind",
    "ProfileSpec",
    "TrajectoryLimits",
    "generate_profile",
    "generate_move_l",
]
