"""Optional, SDK-neutral real-robot control contracts."""

from igris_pyroki.robot.command import CapturedCommandComposer
from igris_pyroki.robot.experiment_log import (
    ExperimentPaths,
    ExperimentRecorder,
    ResultKind,
)
from igris_pyroki.robot.motion import (
    BimanualMotionController,
    MotionState,
    MotionStatus,
)
from igris_pyroki.robot.preflight import (
    PreflightConfig,
    PreflightReport,
    RealRobotPreflight,
)
from igris_pyroki.robot.sdk_transport import IgrisSdkTransport
from igris_pyroki.robot.session import RealRobotSession, RobotTransport
from igris_pyroki.robot.state_monitor import ReadOnlyRobotStateMonitor
from igris_pyroki.robot.trajectory import (
    BimanualPoseSample,
    BimanualPoseTrajectory,
    ProfileKind,
    ProfileSpec,
    TrajectoryLimits,
    generate_profile,
)
from igris_pyroki.robot.trajectory_planner import (
    ArmJointTrajectory,
    BimanualTrajectoryPlanner,
    PlanFailure,
    PlannedArmTrajectory,
)
from igris_pyroki.robot.trajectory_executor import (
    ExecutorStatus,
    SubmitFrame,
    TrajectoryExecutor,
)
from igris_pyroki.robot.types import (
    CommandFrame,
    ControlState,
    LowCmdSnapshot,
    LowStateSnapshot,
    RobotControlConfig,
    SessionStatus,
)

__all__ = [
    "ArmJointTrajectory",
    "BimanualPoseSample",
    "BimanualPoseTrajectory",
    "BimanualMotionController",
    "BimanualTrajectoryPlanner",
    "CapturedCommandComposer",
    "CommandFrame",
    "ControlState",
    "ExecutorStatus",
    "ExperimentPaths",
    "ExperimentRecorder",
    "LowCmdSnapshot",
    "LowStateSnapshot",
    "MotionState",
    "MotionStatus",
    "PreflightConfig",
    "PreflightReport",
    "PlanFailure",
    "PlannedArmTrajectory",
    "ProfileKind",
    "ProfileSpec",
    "RealRobotPreflight",
    "ReadOnlyRobotStateMonitor",
    "IgrisSdkTransport",
    "RobotControlConfig",
    "RealRobotSession",
    "RobotTransport",
    "ResultKind",
    "SessionStatus",
    "SubmitFrame",
    "TrajectoryLimits",
    "TrajectoryExecutor",
    "generate_profile",
]
