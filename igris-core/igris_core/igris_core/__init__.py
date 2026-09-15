"""User-facing IGRIS-C API.

The package deliberately keeps the manufacturer's :mod:`igris_c_sdk` behind
``SdkBackend``.  Importing :mod:`igris_core` does not initialise DDS or create
any publisher.
"""

from .backend import Backend, BackendCapabilities, ExecutionProfile
from .control_types import (
    CommandFrame,
    ControlState,
    LowCmdSnapshot,
    LowStateSnapshot,
    RobotControlConfig,
    SessionStatus,
)
from .joints import (
    ALL_INDICES,
    ARM_INDICES,
    FIXED_WITH_ARMS_ACTIVE_INDICES,
    JOINT_COUNT,
    JOINT_GROUPS,
    LEFT_ARM_INDICES,
    LOWER_BODY_INDICES,
    NECK_INDICES,
    RIGHT_ARM_INDICES,
    SDK_JOINT_NAMES,
    UPPER_BODY_FIXED_INDICES,
    UPPER_BODY_INDICES,
    URDF_JOINT_NAMES,
    JOINT_NAME_TO_INDEX,
    joint_index,
    WAIST_INDICES,
    WRIST_INDICES,
    joint_indices,
)
from .manufacturer import (
    JOINT_POSITION_MAX,
    JOINT_POSITION_MIN,
    MANUFACTURER_KD,
    MANUFACTURER_KP,
    MANUFACTURER_LIMIT_PROFILE,
    MOTOR_POSITION_MAX,
    MOTOR_POSITION_MIN,
    STABLE_ARM_GAINS,
    STABLE_DEFAULT_GAINS,
    STABLE_NECK_GAINS,
)
from .robot import Motion, Robot
from .hand import (
    CONTROL_TABLE as HAND_CONTROL_TABLE,
    DEFAULT_BAUD_RATE as HAND_DEFAULT_BAUD_RATE,
    DEFAULT_DEVICE as HAND_DEFAULT_DEVICE,
    DEFAULT_MOTOR_IDS as HAND_DEFAULT_MOTOR_IDS,
    DynamixelHand,
    DynamixelHandError,
    HandConnectionError,
    HandDeviceError,
    HandParameterError,
    HandReadbackError,
    HandRebootError,
    HandSafetyError,
    HandTransportError,
    HARDWARE_ERROR_FLAGS,
    MAX_CURRENT_MA as HAND_MAX_CURRENT_MA,
    REBOOT_ALERT as HAND_REBOOT_ALERT,
    SUPPORTED_OPERATING_MODES as HAND_SUPPORTED_OPERATING_MODES,
)
from .hand_controller import (
    DEFAULT_HAND_JOINTS,
    DEFAULT_HAND_POSE_DEG,
    HandConfig,
    HandController,
)
from .hand_agent import HandAgent, HandWatchdog
from .hand_remote import HandRpcError, SshHandTransport
from .safe_set import ManufacturerSafeSet, SafeSetPolygon, SafeSetViolation
from .safety import (
    JointLimitSafetyLayer,
    NoSafetyLayer,
    PyRokiSafetyLayer,
    SafetyReport,
    SafetyViolation,
    make_safety_layer,
)
from .sdk_backend import SdkBackend, SdkUnavailableError
from .sim_backend import (
    DeterministicMitTransport,
    ManufacturerSimBackend,
    SimulatorTransport,
)

IgrisRobot = Robot

__all__ = [
    "ALL_INDICES",
    "ARM_INDICES",
    "Backend",
    "BackendCapabilities",
    "CommandFrame",
    "DynamixelHand",
    "DynamixelHandError",
    "DEFAULT_HAND_JOINTS",
    "DEFAULT_HAND_POSE_DEG",
    "ControlState",
    "DeterministicMitTransport",
    "FIXED_WITH_ARMS_ACTIVE_INDICES",
    "ExecutionProfile",
    "HAND_CONTROL_TABLE",
    "HAND_DEFAULT_BAUD_RATE",
    "HAND_DEFAULT_DEVICE",
    "HAND_DEFAULT_MOTOR_IDS",
    "HAND_MAX_CURRENT_MA",
    "HAND_REBOOT_ALERT",
    "HAND_SUPPORTED_OPERATING_MODES",
    "HARDWARE_ERROR_FLAGS",
    "HandAgent",
    "HandConnectionError",
    "HandConfig",
    "HandController",
    "HandDeviceError",
    "HandParameterError",
    "HandReadbackError",
    "HandRebootError",
    "HandRpcError",
    "HandSafetyError",
    "HandTransportError",
    "HandWatchdog",
    "IgrisRobot",
    "JOINT_COUNT",
    "JOINT_GROUPS",
    "JOINT_NAME_TO_INDEX",
    "JOINT_POSITION_MAX",
    "JOINT_POSITION_MIN",
    "LEFT_ARM_INDICES",
    "LOWER_BODY_INDICES",
    "LowCmdSnapshot",
    "LowStateSnapshot",
    "Motion",
    "MANUFACTURER_KD",
    "MANUFACTURER_KP",
    "MANUFACTURER_LIMIT_PROFILE",
    "ManufacturerSafeSet",
    "ManufacturerSimBackend",
    "MOTOR_POSITION_MAX",
    "MOTOR_POSITION_MIN",
    "NECK_INDICES",
    "JointLimitSafetyLayer",
    "NoSafetyLayer",
    "PyRokiSafetyLayer",
    "RIGHT_ARM_INDICES",
    "Robot",
    "RobotControlConfig",
    "SDK_JOINT_NAMES",
    "SessionStatus",
    "SdkBackend",
    "SdkUnavailableError",
    "SshHandTransport",
    "SimulatorTransport",
    "SafetyReport",
    "SafetyViolation",
    "SafeSetPolygon",
    "SafeSetViolation",
    "STABLE_ARM_GAINS",
    "STABLE_DEFAULT_GAINS",
    "STABLE_NECK_GAINS",
    "UPPER_BODY_FIXED_INDICES",
    "UPPER_BODY_INDICES",
    "URDF_JOINT_NAMES",
    "WAIST_INDICES",
    "WRIST_INDICES",
    "joint_indices",
    "joint_index",
    "make_safety_layer",
]

# Project_Humanoid WALK_LOW integration; see INTEGRATION.md.
from .streaming import WalkLowCommandGate, upper_body_gains, validate_upper_body_command

__all__ += ["WalkLowCommandGate", "upper_body_gains", "validate_upper_body_command"]
