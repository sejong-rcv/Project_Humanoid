"""Transport-free LowState conversion for the PyRoki AF_UNIX worker."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any, Callable

from .pyroki_protocol import StateMessage


DEFAULT_TORSO_TO_IMU_WXYZ = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)


def _normalized_wxyz(values: Any, label: str) -> tuple[float, float, float, float]:
    try:
        quaternion = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain four finite real values") from exc
    if len(quaternion) != 4 or not all(math.isfinite(value) for value in quaternion):
        raise ValueError(f"{label} must contain four finite real values")
    norm = math.sqrt(sum(value * value for value in quaternion))
    if norm <= 1.0e-12:
        raise ValueError(f"{label} must have non-zero norm")
    result = tuple(value / norm for value in quaternion)
    if result[0] < 0.0:
        result = tuple(-value for value in result)
    return result


def _multiply_wxyz(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return _normalized_wxyz(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        "corrected IMU quaternion",
    )


def _inverse_wxyz(
    quaternion: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w, x, y, z = quaternion
    return w, -x, -y, -z


def _axis_angle_wxyz(
    axis: tuple[float, float, float], angle: float,
) -> tuple[float, float, float, float]:
    half_angle = angle / 2.0
    scale = math.sin(half_angle)
    return _normalized_wxyz(
        (math.cos(half_angle), *(scale * value for value in axis)),
        "waist joint quaternion",
    )


def _rpy_from_wxyz(
    quaternion: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    w, x, y, z = quaternion
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_term = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(pitch_term)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def pelvis_orientation_from_imu_wxyz(
    imu_wxyz: Any,
    joint_q: Any,
    torso_to_imu_wxyz: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
    """Return pelvis orientation after IMU mount and waist-joint compensation."""
    raw_imu = _normalized_wxyz(imu_wxyz, "LowState IMU quaternion")
    joints = tuple(float(value) for value in joint_q)
    if len(joints) != 31 or not all(math.isfinite(value) for value in joints):
        raise ValueError("joint_q must contain 31 finite real values")
    waist_yaw, waist_roll, waist_pitch = joints[:3]
    pelvis_to_torso = _multiply_wxyz(
        _multiply_wxyz(
            _axis_angle_wxyz((0.0, -1.0, 0.0), waist_pitch),
            _axis_angle_wxyz((-1.0, 0.0, 0.0), waist_roll),
        ),
        _axis_angle_wxyz((0.0, 0.0, -1.0), waist_yaw),
    )
    pelvis_to_imu = _multiply_wxyz(pelvis_to_torso, torso_to_imu_wxyz)
    pelvis_wxyz = _multiply_wxyz(raw_imu, _inverse_wxyz(pelvis_to_imu))
    return pelvis_wxyz, _rpy_from_wxyz(pelvis_wxyz)


@dataclass(frozen=True)
class LatestState:
    snapshot: Any
    sequence: int


@dataclass(frozen=True)
class WorkerLowState:
    """Immutable worker-side state consumed by the PyRoki palm solvers."""

    q_joint: tuple[float, ...]
    received_at_s: float
    imu_wxyz: tuple[float, float, float, float]
    imu_rpy: tuple[float, float, float]


class LatestStateMonitor:
    """Keep the latest accepted protocol state without owning any transport."""

    def __init__(
        self,
        *,
        torso_to_imu_wxyz: tuple[float, float, float, float] = DEFAULT_TORSO_TO_IMU_WXYZ,
        lowstate_factory: Callable[..., Any] | None = None,
    ):
        self._torso_to_imu_wxyz = tuple(torso_to_imu_wxyz)
        self._lowstate_factory = lowstate_factory or self._default_lowstate_factory
        self._lock = threading.Lock()
        self._latest: LatestState | None = None

    @staticmethod
    def _default_lowstate_factory(*args: Any, **kwargs: Any) -> Any:
        return WorkerLowState(*args, **kwargs)

    def update(self, message: StateMessage) -> bool:
        """Convert and retain a strictly newer state message."""
        pelvis_wxyz, pelvis_rpy = pelvis_orientation_from_imu_wxyz(
            message.imu_wxyz,
            message.joint_q,
            self._torso_to_imu_wxyz,
        )
        snapshot = self._lowstate_factory(
            message.joint_q,
            message.sent_at,
            imu_wxyz=pelvis_wxyz,
            imu_rpy=pelvis_rpy,
        )
        latest = LatestState(snapshot, message.sequence)
        with self._lock:
            if self._latest is not None and message.sequence <= self._latest.sequence:
                return False
            self._latest = latest
            return True

    def latest_lowstate(self) -> Any | None:
        latest = self.latest_state()
        return None if latest is None else latest.snapshot

    def latest_state(self) -> LatestState | None:
        with self._lock:
            return self._latest
