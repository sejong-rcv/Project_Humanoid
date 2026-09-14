from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HeaderData:
    seq: int
    sec: int
    nanosec: int
    frame_id: str


@dataclass(frozen=True)
class MotorCmdData:
    id: int
    q: float
    dq: float
    tau: float
    kp: float
    kd: float


@dataclass(frozen=True)
class LowCmdData:
    header: HeaderData
    kinematic_modes: tuple[int, ...]
    motors: tuple[MotorCmdData, ...]


@dataclass(frozen=True)
class LowStateData:
    received_at: float
    joint_q: tuple[float, ...]
    imu_wxyz: tuple[float, ...] | None = None
    sdk_message: object | None = None
