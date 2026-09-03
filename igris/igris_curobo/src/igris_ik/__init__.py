"""cuRobo-backed upper-body IK for IGRIS-C: hands (6D) + head (yaw/pitch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.result import IKDiagnostics, IKResult
from igris_ik.workspace import FixedWaistWorkspace

if TYPE_CHECKING:
    from igris_ik.gmr import GmrTrajectory, GmrUpperBodyReplay
    from igris_ik.ik import UpperBodyIK
    from igris_ik.ik_config import IKConfig

__all__ = [
    "FixedWaistWorkspace",
    "GmrTrajectory",
    "GmrUpperBodyReplay",
    "IKConfig",
    "IKDiagnostics",
    "IKResult",
    "Pose",
    "RobotConfiguration",
    "UpperBodyIK",
    "UpperBodyTargets",
]


def __getattr__(name: str) -> Any:
    """Import the solver, config, and GMR modules only when their names are used."""
    if name == "UpperBodyIK":
        from igris_ik.ik import UpperBodyIK

        return UpperBodyIK
    if name == "IKConfig":
        from igris_ik.ik_config import IKConfig

        return IKConfig
    if name in {"GmrTrajectory", "GmrUpperBodyReplay"}:
        from igris_ik.gmr import GmrTrajectory, GmrUpperBodyReplay

        return {
            "GmrTrajectory": GmrTrajectory,
            "GmrUpperBodyReplay": GmrUpperBodyReplay,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
