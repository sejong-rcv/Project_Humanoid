"""Standalone Dynamixel hand control and remote-agent interfaces."""

from .device import (
    CONTROL_TABLE,
    DEFAULT_BAUD_RATE,
    DEFAULT_DEVICE,
    DEFAULT_MOTOR_IDS,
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
    MAX_CURRENT_MA,
    MAX_POSITION_P_GAIN,
    REBOOT_ALERT,
    SUPPORTED_OPERATING_MODES,
)
from .controller import (
    DEFAULT_BOX_CLAMP_FRICTION_COEFFICIENT,
    DEFAULT_BOX_CLAMP_MASS_KG,
    DEFAULT_BOX_CLAMP_SAFETY_FACTOR,
    DEFAULT_HAND_JOINTS,
    DEFAULT_HAND_POSE_DEG,
    DEFAULT_MCP_AXIS_SIGNS,
    DEFAULT_MCP_FREE_CURRENT_MA,
    DEFAULT_MCP_JOINTS,
    DEFAULT_MCP_TORQUE_CONSTANT_NM_PER_A,
    DEFAULT_MCP_URDF_JOINTS,
    DEFAULT_POSE_PATH,
    DEFAULT_POSITION_P_GAIN,
    HandConfig,
    HandController,
    TWO_KG_MCP_TRIAL_CURRENT_MA,
)
__all__ = [
    "CONTROL_TABLE",
    "DEFAULT_BAUD_RATE",
    "DEFAULT_BOX_CLAMP_FRICTION_COEFFICIENT",
    "DEFAULT_BOX_CLAMP_MASS_KG",
    "DEFAULT_BOX_CLAMP_SAFETY_FACTOR",
    "DEFAULT_DEVICE",
    "DEFAULT_HAND_JOINTS",
    "DEFAULT_HAND_POSE_DEG",
    "DEFAULT_MOTOR_IDS",
    "DEFAULT_MCP_AXIS_SIGNS",
    "DEFAULT_MCP_FREE_CURRENT_MA",
    "DEFAULT_MCP_JOINTS",
    "DEFAULT_MCP_TORQUE_CONSTANT_NM_PER_A",
    "DEFAULT_MCP_URDF_JOINTS",
    "DEFAULT_POSE_PATH",
    "DEFAULT_POSITION_P_GAIN",
    "DynamixelHand",
    "DynamixelHandError",
    "HandAgent",
    "HandConfig",
    "HandConnectionError",
    "HandController",
    "HandDeviceError",
    "HandParameterError",
    "HandReadbackError",
    "HandRebootError",
    "HandRpcError",
    "HandSafetyError",
    "HandTransportError",
    "HandWatchdog",
    "HARDWARE_ERROR_FLAGS",
    "MAX_CURRENT_MA",
    "MAX_POSITION_P_GAIN",
    "REBOOT_ALERT",
    "SUPPORTED_OPERATING_MODES",
    "SshHandTransport",
    "TWO_KG_MCP_TRIAL_CURRENT_MA",
]


def __getattr__(name: str):
    """Load daemon/SSH helpers only when their API is requested."""

    if name in {"HandAgent", "HandWatchdog"}:
        from .agent import HandAgent, HandWatchdog

        return {"HandAgent": HandAgent, "HandWatchdog": HandWatchdog}[name]
    if name in {"HandRpcError", "SshHandTransport"}:
        from .remote import HandRpcError, SshHandTransport

        return {"HandRpcError": HandRpcError, "SshHandTransport": SshHandTransport}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
