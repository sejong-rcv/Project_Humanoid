"""Existing cuRobo algorithms behind IGRIS module and value contracts.

Install igris-ik separately in its CUDA environment. Importing this namespace
does not load JAX, torch, the native SDK, or start robot communication.
"""
from importlib import import_module

from igris_pyroki import HandPoses, Pose, PoseDelta, RobotConfiguration, UpperBodyPoses

_MODULES = {
    "solver": ("BimanualIK", "RealtimeBimanualIK", "HandIK", "HandIKConfig", "SolverConfig"),
    "upper_body": ("UpperBodyIK", "RealtimeUpperBodyIK", "UpperBodySolverConfig", "IKConfig"),
    "wrist_orientation": ("WristOrientationIK", "WristAxisAlignmentIK"),
    "waist_assist": ("WaistAssistedBimanualIK", "WaistAssistConfig"),
    "realtime": ("SeparatedWaistIK",),
    "gmr": ("GmrTrajectory", "GmrUpperBodyReplay"),
}
_EXPORTS = {name: module for module, names in _MODULES.items() for name in names}
__all__ = ["HandPoses", "Pose", "PoseDelta", "RobotConfiguration", "UpperBodyPoses", *_EXPORTS]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
