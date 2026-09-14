"""Minimum-motion full-arm approach for ground-aligned facing palms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
import time
from typing import Literal

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.palm_facing import PalmFacingSolution, palm_center_poses
from igris_pyroki.result import IKResult
from igris_pyroki.solver_interfaces import BimanualSolver as BimanualIK
from igris_pyroki.solver_interfaces import WristOrientationSolver as WristOrientationIK


DEFAULT_MINIMUM_PALM_GAP_M = 0.10
DEFAULT_ELBOW_OUTWARD_OFFSETS_M = tuple(
    float(value) for value in np.arange(0.01, 0.081, 0.01)
)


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


@dataclass(frozen=True)
class ApproachPlanningTiming:
    """Wall times; detour_s includes its IK/path work, not an additive bucket.

    ik_s includes target construction and FK for the direct solve.
    """

    total_s: float
    ik_s: float
    collision_s: float
    detour_s: float
    ik_calls: int
    path_checks: int


@dataclass(frozen=True)
class PalmApproachRoute:
    """Direct or elbow-out collision-aware route to a palm approach target."""

    approach_solution: PalmApproachSolution
    mode: Literal["direct", "detour", "blocked"]
    waypoint_configuration: RobotConfiguration | None
    elbow_outward_offset_m: float
    min_collision_distance_m: float
    total_arm_motion_rad: float
    last_safe_configuration: RobotConfiguration
    timing: ApproachPlanningTiming | None = None

    @property
    def success(self) -> bool:
        return self.mode in ("direct", "detour") and self.approach_solution.success

    @property
    def configuration(self) -> RobotConfiguration:
        return self.approach_solution.configuration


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
    start_configuration: RobotConfiguration | None = None,
) -> PalmApproachSolution:
    """Solve a symmetric palm approach relative to the facing configuration.

    By default the full-arm solver starts at the facing configuration. A
    sequential planner may instead provide the previous certified endpoint,
    making the rest cost local to the adjacent trajectory segment. This
    function computes a candidate only and never sends robot commands.
    """

    if not isinstance(ik, BimanualIK) or isinstance(ik, WristOrientationIK):
        raise ValueError("ik must be a full-arm BimanualIK")
    if not isinstance(facing_solution, PalmFacingSolution):
        raise ValueError("facing_solution must be a PalmFacingSolution")
    start = (
        facing_solution.configuration
        if start_configuration is None
        else start_configuration
    )
    if not isinstance(start, RobotConfiguration):
        raise ValueError("start_configuration must be a RobotConfiguration")
    targets = palm_approach_hand_root_targets(
        facing_solution.solved_hands,
        approach_ratio=approach_ratio,
        minimum_gap_m=minimum_gap_m,
    )
    ratio = _finite_float(approach_ratio, "approach_ratio")
    initial_gap = palm_gap_m(facing_solution.solved_hands)
    target_gap = palm_gap_m(targets)
    ik.reset(start)
    ik_result = ik.solve(
        start,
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


def _arm_motion(
    start: RobotConfiguration,
    waypoint: RobotConfiguration,
    end: RobotConfiguration,
) -> float:
    first = waypoint.q_sdk[ARM_SDK_INDICES] - start.q_sdk[ARM_SDK_INDICES]
    second = end.q_sdk[ARM_SDK_INDICES] - waypoint.q_sdk[ARM_SDK_INDICES]
    return float(np.linalg.norm(first) + np.linalg.norm(second))


def solve_collision_aware_palm_approach(
    ik: BimanualIK,
    facing_solution: PalmFacingSolution,
    *,
    approach_ratio: float,
    minimum_gap_m: float = DEFAULT_MINIMUM_PALM_GAP_M,
    elbow_outward_offsets_m: Sequence[float] = DEFAULT_ELBOW_OUTWARD_OFFSETS_M,
    start_configuration: RobotConfiguration | None = None,
) -> PalmApproachRoute:
    """Prefer the direct path, then search elbow-out two-segment detours.

    This is a read-only planner: it computes configurations and collision
    samples but never publishes commands. The hand 6D targets remain fixed at
    both the elbow-out waypoint and the final approach configuration.
    """

    started = time.perf_counter()
    elapsed = {"ik": 0.0, "collision": 0.0}
    calls = {"ik": 0, "collision": 0}
    detour_started = None

    def timed(kind, fn, *args, **kwargs):
        begin = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed[kind] += time.perf_counter() - begin
            calls[kind] += 1

    def finish(route):
        end = time.perf_counter()
        return replace(route, timing=ApproachPlanningTiming(
            total_s=end-started,
            ik_s=elapsed["ik"], collision_s=elapsed["collision"],
            detour_s=0.0 if detour_started is None else end-detour_started,
            ik_calls=calls["ik"], path_checks=calls["collision"],
        ))

    start = (
        facing_solution.configuration
        if start_configuration is None
        else start_configuration
    )
    if not isinstance(start, RobotConfiguration):
        raise ValueError("start_configuration must be a RobotConfiguration")
    direct = timed("ik", solve_minimum_motion_palm_approach,
        ik,
        facing_solution,
        approach_ratio=approach_ratio,
        minimum_gap_m=minimum_gap_m,
        start_configuration=start,
    )
    direct_path = timed("collision", ik.check_self_collision_path,
        start,
        direct.configuration,
    )
    direct_motion = _arm_motion(
        start,
        start,
        direct.configuration,
    )
    if direct.success and direct_path.collision_free:
        return finish(PalmApproachRoute(
            approach_solution=direct,
            mode="direct",
            waypoint_configuration=None,
            elbow_outward_offset_m=0.0,
            min_collision_distance_m=direct_path.min_collision_distance_m,
            total_arm_motion_rad=direct_motion,
            last_safe_configuration=direct.configuration,
        ))

    # Optional backends can implement direct pose IK without an elbow objective.
    # Keep the blocked result explicit; never turn a failed direct path into a
    # successful route or accidentally enter another optimizer implementation.
    if not all(callable(getattr(ik, name, None)) for name in (
        "elbow_outward_coordinates", "solve_with_elbow_outward_targets"
    )):
        blocked = replace(direct, ik_result=replace(direct.ik_result, success=False,
            reasons=(*direct.ik_result.reasons, "elbow_detour_unavailable")))
        return finish(PalmApproachRoute(
            approach_solution=blocked, mode="blocked", waypoint_configuration=None,
            elbow_outward_offset_m=0.0, min_collision_distance_m=direct_path.min_collision_distance_m,
            total_arm_motion_rad=direct_motion, last_safe_configuration=direct_path.last_safe_configuration,
        ))

    detour_started = time.perf_counter()
    offsets = tuple(
        _finite_float(value, "elbow_outward_offsets_m")
        for value in elbow_outward_offsets_m
    )
    if any(value <= 0.0 for value in offsets):
        raise ValueError("elbow_outward_offsets_m values must be positive")
    base_outward = ik.elbow_outward_coordinates(start)
    start_hands = ik.forward(start)
    candidates: list[PalmApproachRoute] = []
    for offset in offsets:
        target_outward = base_outward + offset
        ik.reset(start)
        waypoint_result = timed("ik", ik.solve_with_elbow_outward_targets,
            start,
            start_hands.left,
            start_hands.right,
            target_outward,
        )
        if not waypoint_result.success:
            continue
        first_path = timed("collision", ik.check_self_collision_path,
            start,
            waypoint_result.configuration,
        )
        if not first_path.collision_free:
            continue

        ik.reset(waypoint_result.configuration)
        final_result = timed("ik", ik.solve_with_elbow_outward_targets,
            waypoint_result.configuration,
            direct.target_hands.left,
            direct.target_hands.right,
            target_outward,
        )
        if not final_result.success:
            continue
        second_path = timed("collision", ik.check_self_collision_path,
            waypoint_result.configuration,
            final_result.configuration,
        )
        if not second_path.collision_free:
            continue
        solved_hands = ik.forward(final_result.configuration)
        approach = PalmApproachSolution(
            facing_solution=facing_solution,
            approach_ratio=direct.approach_ratio,
            initial_gap_m=direct.initial_gap_m,
            target_gap_m=direct.target_gap_m,
            target_hands=direct.target_hands,
            ik_result=final_result,
            solved_hands=solved_hands,
            actual_gap_m=palm_gap_m(solved_hands),
        )
        candidates.append(
            PalmApproachRoute(
                approach_solution=approach,
                mode="detour",
                waypoint_configuration=waypoint_result.configuration,
                elbow_outward_offset_m=offset,
                min_collision_distance_m=min(
                    first_path.min_collision_distance_m,
                    second_path.min_collision_distance_m,
                ),
                total_arm_motion_rad=_arm_motion(
                    start,
                    waypoint_result.configuration,
                    final_result.configuration,
                ),
                last_safe_configuration=final_result.configuration,
            )
        )

    if candidates:
        return finish(min(
            candidates,
            key=lambda route: (
                route.total_arm_motion_rad,
                route.elbow_outward_offset_m,
            ),
        ))
    return finish(PalmApproachRoute(
        approach_solution=direct,
        mode="blocked",
        waypoint_configuration=None,
        elbow_outward_offset_m=0.0,
        min_collision_distance_m=direct_path.min_collision_distance_m,
        total_arm_motion_rad=direct_motion,
        last_safe_configuration=direct_path.last_safe_configuration,
    ))
