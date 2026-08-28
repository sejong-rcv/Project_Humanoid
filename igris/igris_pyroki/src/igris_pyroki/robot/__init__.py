"""Optional, SDK-neutral real-robot control contracts."""

from igris_pyroki.robot.command import CapturedCommandComposer
from igris_pyroki.robot.preflight import (
    PreflightConfig,
    PreflightReport,
    RealRobotPreflight,
)
from igris_pyroki.robot.sdk_transport import IgrisSdkTransport
from igris_pyroki.robot.session import RealRobotSession, RobotTransport
from igris_pyroki.robot.types import (
    CommandFrame,
    ControlState,
    LowCmdSnapshot,
    LowStateSnapshot,
    RobotControlConfig,
    SessionStatus,
)

__all__ = [
    "CapturedCommandComposer",
    "CommandFrame",
    "ControlState",
    "LowCmdSnapshot",
    "LowStateSnapshot",
    "PreflightConfig",
    "PreflightReport",
    "RealRobotPreflight",
    "IgrisSdkTransport",
    "RobotControlConfig",
    "RealRobotSession",
    "RobotTransport",
    "SessionStatus",
]
