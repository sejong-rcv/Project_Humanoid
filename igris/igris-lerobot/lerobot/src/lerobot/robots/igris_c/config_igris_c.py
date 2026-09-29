# [wjson] Igris 코드 추가 — IGRIS-C 로봇 설정
#
# IGRIS-C(31 DOF 휴머노이드) 를 LeRobot 로봇으로 쓰기 위한 설정.
# 관측/제어는 DDS(cyclonedds) 로 로봇 NUC 과 주고받는다.

import math
from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.gopro import GoProCameraConfig  # noqa: F401 - register CLI camera type

from ..config import RobotConfig
from .tactile import SerialTactileConfig


@RobotConfig.register_subclass("igris_c")
@dataclass
class IgrisCConfig(RobotConfig):
    # DDS 네트워크 (제어 발행용).
    #  관측 수신 쪽 설정(랜카드·피어 주소)은 igris_io.py 가 소유한다.
    namespace: str = "igris_c_IG17"  # 호기 네임스페이스
    domain: int = 0

    # 사용할 카메라 채널 (로봇이 발행하는 sensor/* 이름, 2026-09-01 실기 30fps 확인 세트)
    #  주의: base RobotConfig 가 `cameras` 를 CameraConfig dict 로 검사하므로
    #        이름을 cam_channels 로 둔다(우리 카메라는 DDS 로 온다).
    cam_channels: tuple = ("eyes_stereo", "rcv_wrist_left", "rcv_wrist_right")

    # Local cameras, e.g. GoPro USB streams, in addition to the DDS channels.
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # Local serial tactile sensors, in addition to the DDS tactile channels.
    tactile: dict[str, SerialTactileConfig] = field(default_factory=dict)

    # tactile 채널 (sensor/* ImageFrame 12×32 32FC1, 100 Hz).
    # 각 채널은 observation.<이름>_raw (float32 384) + observation.images.<이름>_heatmap 이 된다.
    tactile_channels: tuple = ("rcv_tactile_left", "rcv_tactile_right")

    # Separate torque arrays; observation.state/action remain position-only.
    record_joint_torque: bool = False
    lowstate_timeout_s: float = 0.5

    # --- 안전장치 -------------------------------------------------------
    # True 여야 send_action 이 실제로 로봇에 관절 명령을 발행한다.
    # 수집(record)은 사람이 마스터암으로 조작하므로 False 로 둔다.
    # 정책 추론(rollout)으로 로봇을 직접 움직일 때만 켠다.
    allow_control: bool = False

    # 저수준 제어 게인 (검증 전까지 0 = 토크 없음)
    default_kp: float = 0.0
    default_kd: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.lowstate_timeout_s) or self.lowstate_timeout_s <= 0:
            raise ValueError("lowstate_timeout_s must be finite and positive")
        if self.record_joint_torque and self.type == "igris_c_umi":
            raise ValueError("record_joint_torque requires a robot LowState subscription")
        ports = [sensor.port for sensor in self.tactile.values()]
        if len(ports) != len(set(ports)):
            raise ValueError("Each tactile sensor requires a distinct serial port")
        dds_names = {
            channel.removeprefix("rcv_") if channel in ("rcv_tactile_left", "rcv_tactile_right") else channel
            for channel in self.tactile_channels
        }
        for name in self.tactile:
            if not name.isidentifier():
                raise ValueError("Tactile names must be identifiers, e.g. tactile_left")
            if name in dds_names:
                raise ValueError(f"Local and DDS tactile feature collision: {name}")


@RobotConfig.register_subclass("igris_c_upper")
@dataclass
class IgrisCUpperConfig(IgrisCConfig):
    """MasterArm body command subset: left/right arms, DDS indices 15–28 (PJS)."""
