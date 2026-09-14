"""Optional, SDK-neutral real-robot control contracts."""

from igris_ik.robot.experiment_log import (
    ExperimentPaths,
    ExperimentRecorder,
    ResultKind,
)
from igris_ik.robot.trajectory import (
    BimanualPoseSample,
    BimanualPoseTrajectory,
    ProfileKind,
    ProfileSpec,
    TrajectoryLimits,
    generate_profile,
)
from igris_ik.robot.trajectory_planner import (
    ArmJointTrajectory,
    BimanualTrajectoryPlanner,
    PlanFailure,
    PlannedArmTrajectory,
)
from igris_ik.robot.trajectory_executor import (
    ExecutorStatus,
    TrajectoryExecutor,
)

__all__ = [
    "ArmJointTrajectory",
    "BimanualPoseSample",
    "BimanualPoseTrajectory",
    "BimanualTrajectoryPlanner",
    "ExecutorStatus",
    "ExperimentPaths",
    "ExperimentRecorder",
    "PlanFailure",
    "PlannedArmTrajectory",
    "ProfileKind",
    "ProfileSpec",
    "ResultKind",
    "TrajectoryExecutor",
    "TrajectoryLimits",
    "generate_profile",
]
