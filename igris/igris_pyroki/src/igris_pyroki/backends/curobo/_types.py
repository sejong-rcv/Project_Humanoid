"""Explicit value conversions; SDK angles stay radians and poses stay wxyz/metres."""
from dataclasses import dataclass

from igris_ik.configuration import RobotConfiguration as NativeConfiguration
from igris_ik.geometry import HandPoses as NativeHands, Pose as NativePose
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose, UpperBodyPoses
from igris_pyroki.result import (
    IKResult, SolverDiagnostics, UpperBodyDiagnostics, UpperBodyIKResult,
    WaistAssistDiagnostics, WaistAssistIKResult,
)


def configuration(value):
    if isinstance(value, (RobotConfiguration, NativeConfiguration)):
        value = value.q_sdk
    return NativeConfiguration.from_sdk(value)


def pose(value):
    if not isinstance(value, (Pose, NativePose)):
        raise ValueError("target must be a Pose")
    return NativePose(value.position, value.wxyz)


def hands(value):
    if not isinstance(value, (HandPoses, NativeHands)):
        raise ValueError("targets must be HandPoses")
    return NativeHands(pose(value.left), pose(value.right))


def public_pose(value):
    return Pose(value.position, value.wxyz)


def public_hands(value):
    return HandPoses(public_pose(value.left), public_pose(value.right))


def public_upper(value):
    return UpperBodyPoses(public_pose(value.torso), public_pose(value.left), public_pose(value.right))


@dataclass(frozen=True)
class CuroboDiagnostics(SolverDiagnostics):
    used_global: bool = False


@dataclass(frozen=True)
class CuroboUpperDiagnostics(UpperBodyDiagnostics):
    used_global: bool = False


@dataclass(frozen=True)
class CuroboWaistDiagnostics(WaistAssistDiagnostics):
    used_global: bool = False


class _Constraints:
    @property
    def feasible(self):
        return self.collision_free and self.constraints_satisfied


@dataclass(frozen=True)
class CuroboResult(IKResult, _Constraints):
    constraints_satisfied: bool = True


@dataclass(frozen=True)
class CuroboUpperResult(UpperBodyIKResult, _Constraints):
    constraints_satisfied: bool = True


@dataclass(frozen=True)
class CuroboWaistResult(WaistAssistIKResult, _Constraints):
    constraints_satisfied: bool = True


def result(value, distance):
    d = value.diagnostics
    diagnostics = CuroboDiagnostics(
        d.solve_time_s, d.left_position_error_m, d.right_position_error_m,
        d.left_orientation_error_rad, d.right_orientation_error_rad, distance, d.used_global)
    return CuroboResult(RobotConfiguration(value.q_sdk), value.success and value.feasible,
                        value.collision_free, value.reasons, diagnostics, value.constraints_satisfied)
