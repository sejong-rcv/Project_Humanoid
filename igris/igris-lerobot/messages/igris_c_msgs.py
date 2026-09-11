"""
IGRIS-C DDS Message Types for Python
=====================================
DDS 메시지 타입은 더 이상 손으로 작성하지 않는다 — igris_c SDK 의 IDL
(`igris_c_sdk/idl/igris_c_msgs.idl`)에서 idlc 로 생성한 `igris_c_msgs_generated`
모듈을 re-export 한다.

배경(2026-06-23 통합테스트 사고): 손수 작성한 타입 미러는 SDK IDL 과 XTypes 지문이
어긋나기 쉽고(특히 enum 확장·string 멤버), 그러면 SPDP/SEDP 는 와도 **user data 0
sample**(reader/writer 매칭 거부)이 된다. SDK GUI(C++ idlc 생성)는 받는데 record 만
못 받던 lowstate/service 불일치의 근본 원인이 이 손수 미러 드리프트였다.
→ 타입은 항상 IDL 에서 생성(`igris_c_msgs_generated`), 이 파일은 그걸 공개 API 로
re-export + 호기 namespace 로직(RobotTopics/ServiceRequest/TopicNames)·헬퍼만 둔다.

재생성 방법은 `igris_c_msgs_generated.py` 상단 주석 참조.

Usage(불변):
    from messages.igris_c_msgs import LowState, HandState, TorqueCmd, ...
"""

import os
from enum import Enum
from typing import Optional

# --- DDS 타입: IDL 생성본 re-export (손수 작성 금지 — 위 docstring 참조) ---
from messages.igris_c_msgs_generated import (
    KinematicMode,
    Header,
    IMUState,
    MotorCmd,
    LowCmd,
    HandCmd,
    Vector3,
    Twist,
    WalkTwist,
    MotorState,
    JointState,
    LowState,
    HandState,
    RelayState,
    EStopState,
    BmsConnState,
    BmsInitState,
    BmsState,
    BmsInitType,
    BmsInitCmd,
    TorqueType,
    TorqueCmd,
    RobotControlState,
    RobotEnvironment,
    RobotState,
    ControlModeCommandType,
    ControlModeCommandRequest,
    MujocoSimCommandType,
    MujocoSimCmd,
    HandInitRequest,
    ServiceResponse,
    ImageFrame,
    CompressedMessage,
    StereoConfigRequest,
    RealsenseConfigRequest,
    MonoConfigRequest,
    Vec3f,
    Vec4f,
    QuestController,
    QuestHand,
    QuestMessage,
    MasterArmConnState,
    JoyState,
    MasterArmState,
    MasterArmModeCmd,
)

# 카메라 프레임은 CompressedMessage 와 동일 wire 타입 (back-compat 별칭).
CameraFrame = CompressedMessage

# -------------------------
# Constants
# -------------------------
N_JOINTS = 31                 # 고정 DOF
N_PARALLEL_LINK_GROUPS = 5    # LowCmd.kinematic_modes 길이 (WAIST/L-ANKLE/R-ANKLE/L-WRIST/R-WRIST)
FRAME_ID_LEN = 256            # Header.frame_id 고정 길이


def _zero_frame_id():
    """Header.frame_id default — 256-byte zero buffer."""
    return [chr(0)] * FRAME_ID_LEN


def make_header(seq: int = 0, sec: int = 0, nanosec: int = 0,
                frame_id: str = "") -> "Header":
    """char[256] 패딩까지 처리해주는 Header 생성 helper.

    record 는 대부분의 cmd 발행에서 header 내용을 의미있게 채우지 않으므로
    호출처 단순화를 위해 default 0 으로 채운 Header 인스턴스를 반환.
    """
    buf = list(frame_id[:FRAME_ID_LEN].ljust(FRAME_ID_LEN, chr(0)))
    return Header(seq=int(seq) & 0xFFFFFFFF,
                  sec=int(sec) & 0xFFFFFFFF,
                  nanosec=int(nanosec) & 0xFFFFFFFF,
                  frame_id=buf)


# -------------------------
# Topic Names
# -------------------------
# DDS Topic namespace prefix — NUC 2026-05 sw 변경 후.
# NUC bridge_real 가 robot.yaml 의 `namespace.suffix_policy: "auto"` 따라 모든 robot 토픽
# (rt/lowstate, rt/lowcmd, rt/bmsstate, rt/service/...) 앞에 `igris_c_<SUFFIX>/` 자동 prefix.
# SUFFIX 는 호기 번호 (예: IG10 = 10호기). 호기마다 다르므로 고정 불가 →
# 런타임에 wire 에서 자동 감지한다 (docs/record/namespace-auto-detect-spec.md).
# 빈 문자열이면 prefix 없이 plain `rt/lowstate` (구버전 NUC 호환).
#
# 카메라 토픽 (igris_c/sensor/...) 은 Jetson 측 publisher 라 별개 (prefix 영향 없음).


def normalize_suffix(suffix: Optional[str]) -> str:
    """호기 suffix 정규화 — None/공백 → "". RobotTopics 와 자동탐지가 공유하는 단일 규칙."""
    return (suffix or "").strip()


class RobotTopics:
    """호기 namespace suffix 로부터 robot DDS 토픽 이름을 resolve 하는 값 객체.

    `igris_c_<suffix>/` prefix 를 robot 토픽에 적용한다. suffix 가 빈 문자열이면
    prefix 없이 plain `rt/...` (구버전 NUC 호환). 카메라 토픽은 Jetson 발행이라
    prefix 대상이 아니다 — `TopicNames.CAMERA_*` 상수를 그대로 쓴다.

    호기는 import 시점이 아니라 connect/re-subscribe 시점에 결정되므로 토픽 이름은
    클래스 상수가 아니라 이 인스턴스에서 resolve 한다. DDSManager 가 활성 인스턴스를
    `self.topics` 로 들고, 호기 변경 시 새 suffix 로 교체한다.
    """

    def __init__(self, suffix: str = ""):
        self.suffix = normalize_suffix(suffix)
        prefix = "igris_c_{}/".format(self.suffix) if self.suffix else ""
        self.prefix = prefix

        # 로봇 상태
        self.LOW_STATE = prefix + "rt/lowstate"
        self.LOW_CMD = prefix + "rt/lowcmd"
        self.BMS_STATE = prefix + "rt/bmsstate"
        self.ROBOT_STATE = prefix + "rt/robotstate"   # 예전 CONTROL_MODE_STATE 대체

        # Hand
        self.HAND_CMD = prefix + "rt/handcmd"
        self.HAND_STATE = prefix + "rt/handstate"

        # 서비스 Request/Response
        self.BMS_INIT_REQUEST = prefix + "rt/service/bms_init/request"
        self.BMS_INIT_RESPONSE = prefix + "rt/service/bms_init/response"
        self.TORQUE_REQUEST = prefix + "rt/service/torque/request"
        self.TORQUE_RESPONSE = prefix + "rt/service/torque/response"
        self.CONTROL_MODE_REQUEST = prefix + "rt/service/control_mode/request"
        self.CONTROL_MODE_RESPONSE = prefix + "rt/service/control_mode/response"
        self.HAND_INIT_REQUEST = prefix + "rt/service/hand_init/request"
        self.HAND_INIT_RESPONSE = prefix + "rt/service/hand_init/response"

    def __repr__(self) -> str:
        return "RobotTopics(suffix={!r})".format(self.suffix)


class ServiceRequest(Enum):
    """송신 서비스 요청의 논리적 식별자.

    호출부는 동결된 토픽 문자열 대신 이 enum 을 넘기고, `send_service_request` 가
    활성 `RobotTopics` 로 실제 토픽을 resolve 한다 — re-subscribe 후에도 항상 현재
    호기의 토픽으로 발사된다 (동결 문자열이면 옛 prefix·죽은 토픽으로 감). 값은
    resolve 에 쓰는 RobotTopics 속성명.
    """

    BMS_INIT = "BMS_INIT_REQUEST"
    TORQUE = "TORQUE_REQUEST"
    CONTROL_MODE = "CONTROL_MODE_REQUEST"
    HAND_INIT = "HAND_INIT_REQUEST"


# 환경변수 기본 suffix — import 시점 1회. 자동탐지가 비활성(env 고정)일 때의 기본값이자
# TopicNames back-compat shim 의 출처. 런타임 호기 변경은 DDSManager.topics 로 처리.
_DEFAULT_SUFFIX = normalize_suffix(os.environ.get("RECORD_DDS_NAMESPACE_SUFFIX"))
_DEFAULT_TOPICS = RobotTopics(_DEFAULT_SUFFIX)


class TopicNames:
    """DDS 토픽 이름 상수 (back-compat shim + 카메라). 출처: NUC bridge_real / igris_c_hand_node strings.

    Robot 토픽은 환경변수 기본 suffix 로 resolve 된 `_DEFAULT_TOPICS` 를 위임 — 즉 이
    상수들은 **import 시점 env 값으로 고정**된다. 런타임 호기 변경 후 정확한 토픽은
    `DDSManager.topics.<NAME>` 를 써야 한다 (이 클래스 상수는 첫 호기/테스트/도구용).
    카메라 토픽은 Jetson 발행이라 prefix 대상이 아니며 항상 고정 상수다.
    """

    # 로봇 상태 (env 기본 suffix 로 resolve — back-compat)
    LOW_STATE = _DEFAULT_TOPICS.LOW_STATE
    LOW_CMD = _DEFAULT_TOPICS.LOW_CMD
    BMS_STATE = _DEFAULT_TOPICS.BMS_STATE
    ROBOT_STATE = _DEFAULT_TOPICS.ROBOT_STATE

    # Hand
    HAND_CMD = _DEFAULT_TOPICS.HAND_CMD
    HAND_STATE = _DEFAULT_TOPICS.HAND_STATE

    # 서비스 Request/Response
    BMS_INIT_REQUEST = _DEFAULT_TOPICS.BMS_INIT_REQUEST
    BMS_INIT_RESPONSE = _DEFAULT_TOPICS.BMS_INIT_RESPONSE
    TORQUE_REQUEST = _DEFAULT_TOPICS.TORQUE_REQUEST
    TORQUE_RESPONSE = _DEFAULT_TOPICS.TORQUE_RESPONSE
    CONTROL_MODE_REQUEST = _DEFAULT_TOPICS.CONTROL_MODE_REQUEST
    CONTROL_MODE_RESPONSE = _DEFAULT_TOPICS.CONTROL_MODE_RESPONSE
    HAND_INIT_REQUEST = _DEFAULT_TOPICS.HAND_INIT_REQUEST
    HAND_INIT_RESPONSE = _DEFAULT_TOPICS.HAND_INIT_RESPONSE

    # 카메라 (igris_c_jetson — Domain 1, NUC route 경유). prefix 적용 안 됨.
    CAMERA_D435_COLOR = "igris_c/sensor/d435_color"
    CAMERA_D435_DEPTH = "igris_c/sensor/d435_depth"
    CAMERA_EYES_STEREO = "igris_c/sensor/eyes_stereo"
    CAMERA_LEFT_HAND = "igris_c/sensor/left_hand"
    CAMERA_RIGHT_HAND = "igris_c/sensor/right_hand"
    CAMERA_DOMAIN_ID = 1


# _DEFAULT_SUFFIX 는 dds_manager 가 호기 자동탐지의 fallback 으로 import 한다.
__all__ = [
    # 생성 타입 (re-export)
    "KinematicMode", "Header", "IMUState", "MotorCmd", "LowCmd", "HandCmd",
    "Vector3", "Twist", "WalkTwist", "MotorState", "JointState", "LowState",
    "HandState", "RelayState", "EStopState", "BmsConnState", "BmsInitState",
    "BmsState", "BmsInitType", "BmsInitCmd", "TorqueType", "TorqueCmd",
    "RobotControlState", "RobotEnvironment", "RobotState",
    "ControlModeCommandType", "ControlModeCommandRequest",
    "MujocoSimCommandType", "MujocoSimCmd", "HandInitRequest", "ServiceResponse",
    "ImageFrame", "CompressedMessage", "CameraFrame", "StereoConfigRequest",
    "RealsenseConfigRequest", "MonoConfigRequest", "Vec3f", "Vec4f",
    "QuestController", "QuestHand", "QuestMessage", "MasterArmConnState",
    "JoyState", "MasterArmState", "MasterArmModeCmd",
    # 손수 로직
    "N_JOINTS", "N_PARALLEL_LINK_GROUPS", "FRAME_ID_LEN",
    "make_header", "normalize_suffix", "RobotTopics", "ServiceRequest",
    "TopicNames", "_DEFAULT_SUFFIX", "_DEFAULT_TOPICS",
]
