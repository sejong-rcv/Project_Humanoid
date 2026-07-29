#!/usr/bin/env python3
"""IK 결과 joint target을 실제 Piper 로봇에 적용하는 최소 wrapper."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Sequence

import numpy as np

from rcv_yor.piper_teleop.arm import PiperArm
from rcv_yor.piper_teleop.config import ARMS, WHOLEBODY_URDF
from rcv_yor.piper_teleop.scripts.fk_teleop_test_replay_gravity import (
    GravityPiperArm,
    firmware_scale_from_mode,
)
from rcv_yor.piper_teleop.scripts.safety import home_hold_then_disable


SixValue = float | Sequence[float] | np.ndarray


@dataclass(frozen=True)
class RobotApplyConfig:
    """로봇 적용부 설정값."""

    side: str = "left"
    stream_hz: float | None = 30.0
    stream_vel: float | None = None
    mit_kp: SixValue | None = None
    mit_kd: SixValue | None = None
    use_gravity: bool = True
    urdf_path: Path = WHOLEBODY_URDF
    gravity_scale: float = 0.1
    gravity_sign: float = 1.0
    firmware_scale: str = "legacy"
    firmware_torque_scale: np.ndarray | None = None
    torque_limit: float = 1.0
    home_settle_s: float = 3.0
    home_on_shutdown: bool = True
    home_last_joint_first: bool = True
    shutdown_pose: str = "home"
    prompt_on_shutdown: bool = True
    print_gravity_summary: bool = True
    confirm_before_enable: bool = True
    start_max_joint_delta: float = 0.15
    warm_start_timeout_s: float = 3.0
    warm_start_tolerance: float = 0.03
    warm_start_poll_s: float = 0.02


class PiperRobotApplier:
    """joint target을 받아 실제 로봇의 MIT target으로 적용한다.

    입력:
      q_target: shape=(6,), IK solver가 만든 joint target(rad)
      dq_target: optional shape=(6,), MIT v_des로 보낼 joint velocity(rad/s)

    출력:
      로봇 내부 streaming target이 갱신된다. 별도 return 값은 없다.
    """

    def __init__(self, config: RobotApplyConfig):
        """arm config를 만들고 PiperArm 핸들을 준비한다."""
        if config.shutdown_pose not in ("home", "disable"):
            raise ValueError("shutdown_pose must be 'home' or 'disable'")
        self.config = config
        self.arm = self._make_arm(config)
        self.connected = False
        self.enabled = False
        print(self.config.stream_hz)

    def connect(self) -> np.ndarray:
        """로봇에 연결하고 현재 joint feedback을 반환한다."""
        self.arm.connect()
        self.connected = True
        q_now = self.get_joint_angles()
        if q_now is None:
            raise RuntimeError(f"[{self.arm.name}] no joint feedback")
        return q_now

    def enable(self) -> None:
        """torque를 켜고 현재 자세 hold streaming을 시작한다."""
        if self.enabled:
            return
        if not self.connected:
            self.connect()
        if self.config.confirm_before_enable:
            print("WARNING: about to enable (torque ON). Arm will HOLD current pose,")
            print("         then follow IK joint targets from the realtime ee pose stream. Keep e-stop ready.")
            input("Press Enter to enable, or Ctrl-C to abort... ")
        if not self.arm.enable():
            raise RuntimeError(f"[{self.arm.name}] enable() timed out")
        self.enabled = True

    def connect_and_enable(self) -> np.ndarray:
        """연결, 현재 joint 읽기, torque enable을 한 번에 수행한다."""
        q_now = self.connect()
        self.enable()
        return q_now

    def home_target(self) -> np.ndarray:
        """설정된 home joint pose를 반환한다."""
        return np.asarray(self.arm.cfg.home, dtype=float)

    def apply_home(self) -> None:
        """설정된 home joint pose를 현재 target으로 적용한다."""
        self.apply(self.home_target())

    def disable_pose_target(self) -> np.ndarray:
        """설정된 disable joint pose를 반환한다."""
        return np.asarray(self.arm.cfg.disable_pose or self.arm.cfg.home, dtype=float)

    def apply_disable_pose(self) -> None:
        """설정된 disable joint pose를 현재 target으로 적용한다."""
        self.apply(self.disable_pose_target())

    def can_start_from(self, q_target: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
        """현재 feedback과 q_target이 충분히 가까운지 확인한다.

        이 함수는 feedback만 읽고 motion command나 torque enable은 하지 않는다.
        """
        q_target = self._validate_q_target(q_target)
        if not self.connected:
            self.connect()
        q_now = self.get_joint_angles()
        if q_now is None:
            raise RuntimeError(f"[{self.arm.name}] no joint feedback")
        q_now = self._validate_q_target(q_now)
        err = q_target - q_now
        return bool(np.max(np.abs(err)) <= self.config.start_max_joint_delta), q_now, err

    def enable_if_close(self, q_target: np.ndarray) -> np.ndarray:
        """q_target이 현재 자세와 가까울 때만 torque enable을 수행한다."""
        ok, q_now, err = self.can_start_from(q_target)
        if not ok:
            max_err = float(np.max(np.abs(err)))
            raise RuntimeError(
                f"[{self.arm.name}] teleop start blocked: "
                f"max joint delta {max_err:.3f} rad exceeds "
                f"{self.config.start_max_joint_delta:.3f} rad; "
                f"current_q={np.round(q_now, 4).tolist()} "
                f"target_q={np.round(np.asarray(q_target, dtype=float), 4).tolist()}"
            )
        self.enable()
        return q_now

    def warm_start_to(self, q_target: np.ndarray) -> np.ndarray:
        """teleop 시작 전 첫 q_target까지 부드럽게 따라가고 feedback으로 확인한다.

        q_target이 현재 feedback과 충분히 가까울 때만 torque enable을 수행한다.
        enable()은 현재 자세 hold로 시작하고, apply()는 PiperArm 내부 stream ramp를
        통해 목표까지 제한 속도로 이동한다.
        """
        q_target = self._validate_q_target(q_target)
        if not self.enabled:
            self.enable_if_close(q_target)
        self.apply(q_target)

        deadline = None
        if self.config.warm_start_timeout_s > 0:
            deadline = time.monotonic() + self.config.warm_start_timeout_s
        while True:
            q_now = self.get_joint_angles()
            if q_now is None:
                raise RuntimeError(f"[{self.arm.name}] no joint feedback during warm start")
            q_now = self._validate_q_target(q_now)
            err = q_target - q_now
            if np.max(np.abs(err)) <= self.config.warm_start_tolerance:
                return q_now
            if deadline is not None:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"[{self.arm.name}] warm start timed out: "
                        f"max joint delta {float(np.max(np.abs(err))):.3f} rad exceeds "
                        f"{self.config.warm_start_tolerance:.3f} rad"
                    )
                time.sleep(self.config.warm_start_poll_s)

    def apply(self, q_target: np.ndarray, dq_target: np.ndarray | None = None) -> None:
        """IK 결과 q_target을 로봇 target으로 적용한다."""
        q_target = self._validate_q_target(q_target)
        if dq_target is not None:
            dq_target = np.asarray(dq_target, dtype=float)
            if dq_target.shape != (6,):
                raise ValueError("dq_target must have shape (6,)")
        if not self.enabled:
            raise RuntimeError("robot must be enabled before apply()")
        self.arm.set_target(q_target, dq_target)

    def get_joint_angles(self) -> np.ndarray | None:
        """현재 로봇 joint angle feedback을 rad 단위로 반환한다."""
        return self.arm.get_joint_angles()

    def stream_stats(self) -> dict[str, float]:
        """MIT streaming thread의 실제 송신 통계를 반환한다."""
        return self.arm.stream_stats()

    def shutdown(self) -> None:
        """필요하면 home으로 보낸 뒤 torque off와 disconnect를 수행한다."""
        if self.enabled:
            home_hold_then_disable(
                [self.arm],
                home_settle_s=self.config.home_settle_s,
                home_on_exit=self.config.home_on_shutdown,
                disable_prompt=self.config.prompt_on_shutdown,
                home_last_joint_first=self.config.home_last_joint_first,
                exit_pose=self.config.shutdown_pose,
            )
            self.enabled = False

        if self.connected:
            self.arm.disconnect()
            self.connected = False

        if self.config.print_gravity_summary and isinstance(self.arm, GravityPiperArm):
            self.arm.print_gravity_summary()

    def _make_arm(self, config: RobotApplyConfig) -> PiperArm:
        """설정에 맞춰 PiperArm 또는 GravityPiperArm을 만든다."""
        if config.side not in ARMS:
            raise ValueError(f"unknown side: {config.side!r}")

        cfg_updates = {}
        if config.stream_hz is not None:
            cfg_updates["stream_hz"] = float(config.stream_hz)
        if config.stream_vel is not None:
            cfg_updates["stream_vel"] = float(config.stream_vel)
        if config.mit_kp is not None:
            cfg_updates["mit_kp"] = _as_six_tuple(config.mit_kp)
        if config.mit_kd is not None:
            cfg_updates["mit_kd"] = _as_six_tuple(config.mit_kd)
        arm_cfg = replace(ARMS[config.side], **cfg_updates)

        if not config.use_gravity:
            return PiperArm(arm_cfg)

        firmware_torque_scale = (
            np.asarray(config.firmware_torque_scale, dtype=float)
            if config.firmware_torque_scale is not None
            else firmware_scale_from_mode(config.firmware_scale)
        )
        return GravityPiperArm(
            arm_cfg,
            side=config.side,
            urdf_path=config.urdf_path,
            gravity_scale=config.gravity_scale,
            gravity_sign=config.gravity_sign,
            firmware_torque_scale=firmware_torque_scale,
            torque_limit=config.torque_limit,
        )

    def _validate_q_target(self, q_target: np.ndarray) -> np.ndarray:
        """joint target/feedback을 6축 rad 벡터로 검증한다."""
        q_target = np.asarray(q_target, dtype=float)
        if q_target.shape != (6,):
            raise ValueError("q_target must have shape (6,)")
        return q_target

    def __enter__(self) -> "PiperRobotApplier":
        """with 문 진입 시 연결과 enable까지 수행한다."""
        self.connect_and_enable()
        return self

    def __exit__(self, *exc) -> None:
        """with 문 종료 시 안전하게 shutdown한다."""
        self.shutdown()


def _as_six_tuple(values: SixValue) -> tuple[float, ...]:
    """scalar 또는 길이 6 sequence를 ArmConfig용 tuple로 바꾼다."""
    arr = np.asarray(values, dtype=float)
    if arr.shape == ():
        return (float(arr),) * 6
    flat = arr.reshape(-1)
    if flat.shape != (6,):
        raise ValueError("value must be one scalar or exactly 6 values")
    return tuple(float(v) for v in flat)
