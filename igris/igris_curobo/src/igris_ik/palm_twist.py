"""Minimum-motion mirrored-Y rotation for opposed IGRIS-C palms."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from igris_ik._rigid import (
    compose_pose,
    quaternion_angle,
    quaternion_multiply,
)
from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import HandPoses, Pose
from igris_ik.hand_ik import BimanualIK, WristOrientationIK
from igris_ik.palm_approach import PalmApproachSolution, palm_gap_m
from igris_ik.palm_facing import PALM_CENTER_OFFSET_M, palm_center_poses
from igris_ik.result import IKResult


@dataclass(frozen=True)
class PalmTwistSolution:
    """Inspectable candidate for one synchronized mirrored-Y rotation."""

    approach_solution: PalmApproachSolution
    twist_angle_rad: float
    target_hands: HandPoses
    ik_result: IKResult
    solved_hands: HandPoses
    target_gap_m: float
    actual_gap_m: float
    max_center_error_m: float
    max_orientation_error_rad: float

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
        return self.approach_solution.success and self.ik_result.success

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (*self.approach_solution.reasons, *self.ik_result.reasons)
            )
        )


def _finite_angle(value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("twist_angle_rad must be a finite real value")
    try:
        angle = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("twist_angle_rad must be a finite real value") from exc
    if not math.isfinite(angle):
        raise ValueError("twist_angle_rad must be a finite real value")
    return angle


def _axis_angle_wxyz(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    half = 0.5 * angle_rad
    return np.asarray(
        [math.cos(half), *(math.sin(half) * axis)],
        dtype=np.float64,
    )


def _hand_root_from_palm_center(center: Pose) -> Pose:
    return compose_pose(
        center,
        Pose(
            [0.0, 0.0, -PALM_CENTER_OFFSET_M],
            [1.0, 0.0, 0.0, 0.0],
        ),
    )


def palm_twist_hand_root_targets(
    hands: HandPoses,
    *,
    twist_angle_rad: float,
) -> HandPoses:
    """Rotate both palm frames about their mirrored local Y axes.

    Palm-center positions stay fixed. Left local ``-Y`` and right local
    ``+Y`` represent the same physical ground-normal axis, so the left hand
    receives the opposite local-Y angle from the right hand. This preserves
    the opposed palms while changing their parallel in-plane angle.
    """

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    angle = _finite_angle(twist_angle_rad)
    if angle == 0.0:
        return hands

    centers = palm_center_poses(hands)
    local_y = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    left_rotation = _axis_angle_wxyz(local_y, -angle)
    right_rotation = _axis_angle_wxyz(local_y, angle)

    target_centers = HandPoses(
        Pose(
            centers.left.position,
            quaternion_multiply(centers.left.wxyz, left_rotation),
        ),
        Pose(
            centers.right.position,
            quaternion_multiply(centers.right.wxyz, right_rotation),
        ),
    )
    return HandPoses(
        _hand_root_from_palm_center(target_centers.left),
        _hand_root_from_palm_center(target_centers.right),
    )


def _pose_errors(
    target_hands: HandPoses,
    solved_hands: HandPoses,
) -> tuple[float, float]:
    target_centers = palm_center_poses(target_hands)
    solved_centers = palm_center_poses(solved_hands)
    center_error = max(
        float(
            np.linalg.norm(
                target_centers.left.position - solved_centers.left.position
            )
        ),
        float(
            np.linalg.norm(
                target_centers.right.position - solved_centers.right.position
            )
        ),
    )
    orientation_error = max(
        quaternion_angle(target_hands.left.wxyz, solved_hands.left.wxyz),
        quaternion_angle(target_hands.right.wxyz, solved_hands.right.wxyz),
    )
    return center_error, orientation_error


def solve_parallel_palm_twist(
    ik: BimanualIK,
    approach_solution: PalmApproachSolution,
    *,
    twist_angle_rad: float,
) -> PalmTwistSolution:
    """Solve a twisted-palm IK candidate from the approach stage's hands.

    A zero angle reuses the approach solution untouched. Any other angle runs a fresh
    global solve: :meth:`HandIK.reset` discards the configuration it is handed, so the
    rest cost pulls towards the package default pose rather than towards the approach
    posture, and the twist is not a minimum-displacement step away from it. Anchoring the
    rest target to the previous stage is a documented follow-up.
    This is a computation-only API and never sends commands.
    """

    if not isinstance(ik, BimanualIK) or isinstance(ik, WristOrientationIK):
        raise ValueError("ik must be a full-arm BimanualIK")
    if not isinstance(approach_solution, PalmApproachSolution):
        raise ValueError("approach_solution must be a PalmApproachSolution")
    angle = _finite_angle(twist_angle_rad)
    targets = palm_twist_hand_root_targets(
        approach_solution.solved_hands,
        twist_angle_rad=angle,
    )

    if angle == 0.0:
        ik_result = approach_solution.ik_result
        solved_hands = approach_solution.solved_hands
    else:
        ik.reset(approach_solution.configuration)
        ik_result = ik.solve(
            approach_solution.configuration,
            targets.left,
            targets.right,
        )
        solved_hands = ik.forward(ik_result.configuration)

    center_error, orientation_error = _pose_errors(targets, solved_hands)
    return PalmTwistSolution(
        approach_solution=approach_solution,
        twist_angle_rad=angle,
        target_hands=targets,
        ik_result=ik_result,
        solved_hands=solved_hands,
        target_gap_m=palm_gap_m(targets),
        actual_gap_m=palm_gap_m(solved_hands),
        max_center_error_m=center_error,
        max_orientation_error_rad=orientation_error,
    )
