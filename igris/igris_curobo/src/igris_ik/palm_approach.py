"""Minimum-motion full-arm approach for ground-aligned facing palms."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import HandPoses, Pose
from igris_ik.hand_ik import BimanualIK, WristOrientationIK
from igris_ik.palm_facing import PalmFacingSolution, palm_center_poses
from igris_ik.result import IKResult


DEFAULT_MINIMUM_PALM_GAP_M = 0.10


@dataclass(frozen=True)
class PalmApproachSolution:
    """Inspectable result of one symmetric palm-approach solve."""

    facing_solution: PalmFacingSolution
    approach_ratio: float
    initial_gap_m: float
    target_gap_m: float
    target_hands: HandPoses
    ik_result: IKResult
    solved_hands: HandPoses
    actual_gap_m: float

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
        return self.facing_solution.success and self.ik_result.success

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (*self.facing_solution.reasons, *self.ik_result.reasons)
            )
        )


def _finite_float(value: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a finite real value")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real value") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite real value")
    return result


def palm_gap_m(hands: HandPoses) -> float:
    """Return Euclidean distance between fixed-offset palm centers."""

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    centers = palm_center_poses(hands)
    return float(
        np.linalg.norm(centers.right.position - centers.left.position)
    )


def palm_approach_hand_root_targets(
    hands: HandPoses,
    *,
    approach_ratio: float,
    minimum_gap_m: float = DEFAULT_MINIMUM_PALM_GAP_M,
) -> HandPoses:
    """Move facing hand-root poses symmetrically toward a minimum palm gap."""

    if not isinstance(hands, HandPoses):
        raise ValueError("hands must be a HandPoses value")
    ratio = _finite_float(approach_ratio, "approach_ratio")
    minimum_gap = _finite_float(minimum_gap_m, "minimum_gap_m")
    if ratio < 0.0 or ratio > 1.0:
        raise ValueError("approach_ratio must be within [0, 1]")
    if minimum_gap < 0.0:
        raise ValueError("minimum_gap_m must be non-negative")

    centers = palm_center_poses(hands)
    center_line = centers.right.position - centers.left.position
    initial_gap = float(np.linalg.norm(center_line))
    closing_distance = ratio * max(initial_gap - minimum_gap, 0.0)
    if closing_distance == 0.0:
        return hands
    direction = center_line / initial_gap
    half_delta = 0.5 * closing_distance * direction
    return HandPoses(
        Pose(hands.left.position + half_delta, hands.left.wxyz),
        Pose(hands.right.position - half_delta, hands.right.wxyz),
    )


def solve_minimum_motion_palm_approach(
    ik: BimanualIK,
    facing_solution: PalmFacingSolution,
    *,
    approach_ratio: float,
    minimum_gap_m: float = DEFAULT_MINIMUM_PALM_GAP_M,
) -> PalmApproachSolution:
    """Solve a symmetric palm approach from the facing configuration's hands.

    The approach *targets* are derived from the facing solution, but the solve itself is
    not anchored to it: :meth:`HandIK.reset` discards the configuration it is handed (the
    global solver takes no seed), so this runs a fresh multi-seed solve whose rest cost
    pulls towards the package default pose, not towards the facing posture. The stage can
    therefore land on a different null-space branch than the facing solve did. Anchoring
    the rest target to the previous stage is a documented follow-up.
    This function computes a candidate only and never sends robot commands.
    """

    if not isinstance(ik, BimanualIK) or isinstance(ik, WristOrientationIK):
        raise ValueError("ik must be a full-arm BimanualIK")
    if not isinstance(facing_solution, PalmFacingSolution):
        raise ValueError("facing_solution must be a PalmFacingSolution")
    targets = palm_approach_hand_root_targets(
        facing_solution.solved_hands,
        approach_ratio=approach_ratio,
        minimum_gap_m=minimum_gap_m,
    )
    ratio = _finite_float(approach_ratio, "approach_ratio")
    initial_gap = palm_gap_m(facing_solution.solved_hands)
    target_gap = palm_gap_m(targets)
    ik.reset(facing_solution.configuration)
    ik_result = ik.solve(
        facing_solution.configuration,
        targets.left,
        targets.right,
    )
    solved_hands = ik.forward(ik_result.configuration)
    return PalmApproachSolution(
        facing_solution=facing_solution,
        approach_ratio=ratio,
        initial_gap_m=initial_gap,
        target_gap_m=target_gap,
        target_hands=targets,
        ik_result=ik_result,
        solved_hands=solved_hands,
        actual_gap_m=palm_gap_m(solved_hands),
    )
