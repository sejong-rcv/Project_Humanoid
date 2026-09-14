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
    "ControlState",
    "DeterministicMitTransport",
    "FIXED_WITH_ARMS_ACTIVE_INDICES",
    "ExecutionProfile",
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
