"""Independent bimanual and three-pose upper-body IK for IGRIS-C."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose, PoseDelta, UpperBodyPoses
from igris_pyroki.result import IKResult, UpperBodyDiagnostics, UpperBodyIKResult
from igris_pyroki.workspace import FixedWaistWorkspace

if TYPE_CHECKING:
    from igris_pyroki.gmr import GmrTrajectory, GmrUpperBodyReplay
    from igris_pyroki.solver import (
        BimanualIK,
        RealtimeBimanualIK,
        RealtimeBimanualSolverConfig,
        SolverConfig,
    )
    from igris_pyroki.upper_body import (
        RealtimeUpperBodyIK,
        RealtimeUpperBodySolverConfig,
        UpperBodyIK,
        UpperBodySolverConfig,
    )

__all__ = [
    "BimanualIK",
    "FixedWaistWorkspace",
    "HandPoses",
    "IKResult",
    "Pose",
    "PoseDelta",
    "RobotConfiguration",
    "SolverConfig",
    "GmrTrajectory",
    "GmrUpperBodyReplay",
    "UpperBodyDiagnostics",
    "UpperBodyIK",
    "RealtimeUpperBodyIK",
    "RealtimeUpperBodySolverConfig",
    "RealtimeBimanualIK",
    "RealtimeBimanualSolverConfig",
    "UpperBodyIKResult",
    "UpperBodyPoses",
    "UpperBodySolverConfig",
]


def __getattr__(name: str) -> Any:
    if name in {
        "BimanualIK",
        "RealtimeBimanualIK",
        "RealtimeBimanualSolverConfig",
        "SolverConfig",
    }:
        from igris_pyroki.solver import (
            BimanualIK,
            RealtimeBimanualIK,
            RealtimeBimanualSolverConfig,
            SolverConfig,
        )

        return {
            "BimanualIK": BimanualIK,
            "RealtimeBimanualIK": RealtimeBimanualIK,
            "RealtimeBimanualSolverConfig": RealtimeBimanualSolverConfig,
            "SolverConfig": SolverConfig,
        }[name]
    if name in {
        "RealtimeUpperBodyIK",
        "RealtimeUpperBodySolverConfig",
        "UpperBodyIK",
        "UpperBodySolverConfig",
    }:
        from igris_pyroki.upper_body import (
            RealtimeUpperBodyIK,
            RealtimeUpperBodySolverConfig,
            UpperBodyIK,
            UpperBodySolverConfig,
        )

        return {
            "RealtimeUpperBodyIK": RealtimeUpperBodyIK,
            "RealtimeUpperBodySolverConfig": RealtimeUpperBodySolverConfig,
            "UpperBodyIK": UpperBodyIK,
            "UpperBodySolverConfig": UpperBodySolverConfig,
        }[name]
    if name in {"GmrTrajectory", "GmrUpperBodyReplay"}:
        from igris_pyroki.gmr import GmrTrajectory, GmrUpperBodyReplay

        return {
            "GmrTrajectory": GmrTrajectory,
            "GmrUpperBodyReplay": GmrUpperBodyReplay,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
