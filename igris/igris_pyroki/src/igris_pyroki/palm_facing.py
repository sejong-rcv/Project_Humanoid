"""Second-stage wrist IK that keeps hands level and faces RCV palms inward."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from igris_pyroki._rigid import compose_pose, quaternion_conjugate, rotate_vector
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.hand_ground_alignment import (
    DEFAULT_ELBOW_PITCH_RAD,
    GroundAlignedWristSolution,
    solve_ground_aligned_wrists,
)
from igris_pyroki.palm_alignment import _quaternion_from_matrix
from igris_pyroki.result import IKResult
from igris_pyroki.solver_interfaces import (
    WristAxisAlignmentSolver as WristAxisAlignmentIK,
    WristOrientationSolver as WristOrientationIK,
)


PALM_CENTER_OFFSET_M = 0.125


@dataclass(frozen=True)
class PalmFacingDiagnostics:
    ground_axis_error_rad: float
    left_facing_error_rad: float
    right_facing_error_rad: float
    palm_opposition_error_rad: float

    def __post_init__(self) -> None:
        values = (
            self.ground_axis_error_rad,
            self.left_facing_error_rad,
            self.right_facing_error_rad,
            self.palm_opposition_error_rad,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("palm-facing diagnostics must be finite and non-negative")


@dataclass(frozen=True)
class PalmFacingSolution:
    ground_solution: GroundAlignedWristSolution
    target_hands: HandPoses
    ik_result: IKResult
    solved_hands: HandPoses
    diagnostics: PalmFacingDiagnostics

    @property
    def result(self) -> IKResult:
        return self.ik_result

    @property
    def configuration(self) -> RobotConfiguration:
        return self.ik_result.configuration

    @property
    def q_sdk(self) -> np.ndarray:
        return self.configuration.q_sdk

    @property
    def success(self) -> bool:
        return self.ground_solution.success and self.ik_result.success

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (*self.ground_solution.reasons, *self.ik_result.reasons)
            )
        )


def _unit_tangent(value: np.ndarray, up: np.ndarray, label: str) -> np.ndarray:
    tangent = value - up * float(value @ up)
    norm = float(np.linalg.norm(tangent))
    if norm < 1.0e-9:
        raise ValueError(f"{label} is degenerate")
    return tangent / norm


def _target_orientation(
    *,
    local_up: np.ndarray,
    local_palm: np.ndarray,
    target_up: np.ndarray,
    target_palm: np.ndarray,
) -> np.ndarray:
    source_palm = _unit_tangent(local_palm, local_up, "palm normal")
    source_side = np.cross(source_palm, local_up)
    source_side /= np.linalg.norm(source_side)
    source = np.column_stack((source_palm, local_up, source_side))

    target_side = np.cross(target_palm, target_up)
    target_side /= np.linalg.norm(target_side)
    target = np.column_stack((target_palm, target_up, target_side))
    return _quaternion_from_matrix(target @ source.T)


def _up_in_pelvis(pelvis_wxyz: Sequence[float]) -> np.ndarray:
    orientation = Pose([0.0, 0.0, 0.0], pelvis_wxyz).wxyz
    return rotate_vector(quaternion_conjugate(orientation), [0.0, 0.0, 1.0])


def palm_center_poses(hands: HandPoses) -> HandPoses:
    """Return palm centers at HAND ROOT local +Z 0.125 m."""

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    offset = Pose(
        [0.0, 0.0, PALM_CENTER_OFFSET_M],
        [1.0, 0.0, 0.0, 0.0],
    )
    return HandPoses(
        compose_pose(hands.left, offset),
        compose_pose(hands.right, offset),
    )


def _palm_center_direction(hands: HandPoses, up: np.ndarray) -> np.ndarray:
    centers = palm_center_poses(hands)
    return _unit_tangent(
        centers.right.position - centers.left.position,
        up,
        "palm-center line",
    )


def palm_facing_hand_root_targets(
    hands: HandPoses,
    *,
    pelvis_wxyz: Sequence[float],
) -> HandPoses:
    """Keep mirrored hand Y axes up and face each palm at the other contact."""

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    up = _up_in_pelvis(pelvis_wxyz)
    left_to_right = _unit_tangent(
        hands.right.position - hands.left.position,
        up,
        "palm-center line",
    )
    return HandPoses(
        Pose(
            hands.left.position,
            _target_orientation(
                local_up=np.asarray([0.0, -1.0, 0.0]),
                local_palm=np.asarray([1.0, 0.0, 0.0]),
                target_up=up,
                target_palm=left_to_right,
            ),
        ),
        Pose(
            hands.right.position,
            _target_orientation(
                local_up=np.asarray([0.0, 1.0, 0.0]),
                local_palm=np.asarray([1.0, 0.0, 0.0]),
                target_up=up,
                target_palm=-left_to_right,
            ),
        ),
    )


def _angle(left: np.ndarray, right: np.ndarray) -> float:
    first = left / np.linalg.norm(left)
    second = right / np.linalg.norm(right)
    return math.acos(float(np.clip(first @ second, -1.0, 1.0)))


def palm_facing_diagnostics(
    hands: HandPoses,
    *,
    pelvis_wxyz: Sequence[float],
) -> PalmFacingDiagnostics:
    """Measure final ground and inward-facing errors at fixed palm centers."""

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    up = _up_in_pelvis(pelvis_wxyz)
    left_to_right = _palm_center_direction(hands, up)
    left_up = rotate_vector(hands.left.wxyz, [0.0, -1.0, 0.0])
    right_up = rotate_vector(hands.right.wxyz, [0.0, 1.0, 0.0])
    left_palm = rotate_vector(hands.left.wxyz, [1.0, 0.0, 0.0])
    right_palm = rotate_vector(hands.right.wxyz, [1.0, 0.0, 0.0])
    return PalmFacingDiagnostics(
        ground_axis_error_rad=max(_angle(left_up, up), _angle(right_up, up)),
        left_facing_error_rad=_angle(left_palm, left_to_right),
        right_facing_error_rad=_angle(right_palm, -left_to_right),
        palm_opposition_error_rad=_angle(left_palm, -right_palm),
    )


def solve_facing_palms(
    ik: WristOrientationIK,
    ground_solution: GroundAlignedWristSolution,
    *,
    pelvis_wxyz: Sequence[float],
) -> PalmFacingSolution:
    """Use a ground-aligned result as the seed for inward-facing palm IK."""

    if not isinstance(ik, WristOrientationIK) or isinstance(
        ik, WristAxisAlignmentIK
    ):
        raise ValueError("ik must be a full WristOrientationIK")
    if not isinstance(ground_solution, GroundAlignedWristSolution):
        raise ValueError("ground_solution must be GroundAlignedWristSolution")
    q_seed = ground_solution.configuration
    targets = palm_facing_hand_root_targets(
        ground_solution.solved_hands,
        pelvis_wxyz=pelvis_wxyz,
    )
    ik_result = ik.solve(q_seed, targets.left, targets.right)
    solved_hands = ik.forward(ik_result.configuration)
    diagnostics = palm_facing_diagnostics(
        solved_hands,
        pelvis_wxyz=pelvis_wxyz,
    )
    return PalmFacingSolution(
        ground_solution=ground_solution,
        target_hands=targets,
        ik_result=ik_result,
        solved_hands=solved_hands,
        diagnostics=diagnostics,
    )


def solve_ground_aligned_facing_palms(
    ground_ik: WristAxisAlignmentIK,
    facing_ik: WristOrientationIK,
    q_sdk: RobotConfiguration | Sequence[float],
    imu_wxyz: Sequence[float],
    *,
    elbow_pitch_rad: Sequence[float] | None = DEFAULT_ELBOW_PITCH_RAD,
) -> PalmFacingSolution:
    """Run ground alignment and inward-facing palm IK in one reusable call.

    This function only computes a best-effort configuration and diagnostics.
    It has no DDS, Viser, or LowCmd dependency and never sends robot commands.
    """

    ground_solution = solve_ground_aligned_wrists(
        ground_ik,
        q_sdk,
        imu_wxyz,
        elbow_pitch_rad=elbow_pitch_rad,
    )
    return solve_facing_palms(
        facing_ik,
        ground_solution,
        pelvis_wxyz=imu_wxyz,
    )
