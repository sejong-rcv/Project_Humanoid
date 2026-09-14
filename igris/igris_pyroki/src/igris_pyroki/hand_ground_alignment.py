"""Reusable IMU-ground-aligned wrist IK pipeline for IGRIS-C."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses
from igris_pyroki.palm_alignment import ground_normal_hand_root_targets
from igris_pyroki.result import IKResult, SolverDiagnostics
from igris_pyroki.solver_interfaces import WristAxisAlignmentSolver as WristAxisAlignmentIK


ELBOW_SDK_INDICES = (18, 25)
DEFAULT_ELBOW_PITCH_RAD = (-math.pi / 3.0, -math.pi / 3.0)


@dataclass(frozen=True)
class GroundAlignedWristSolution:
    """All inspectable stages of one ground-aligned wrist IK solve.

    The target convention is specific to the IGRIS hand-root frames: left
    ``-Y`` and right ``+Y`` point along the upward ground normal. Hand-root
    ``X`` and ``Z`` therefore remain in the ground tangent plane.
    """

    seed_configuration: RobotConfiguration
    seed_hands: HandPoses
    target_hands: HandPoses
    ik_result: IKResult
    solved_hands: HandPoses

    def __post_init__(self) -> None:
        if not isinstance(self.seed_configuration, RobotConfiguration):
            raise ValueError("seed_configuration must be a RobotConfiguration")
        if not all(
            isinstance(value, HandPoses)
            for value in (self.seed_hands, self.target_hands, self.solved_hands)
        ):
            raise ValueError("hand stages must be HandPoses")
        if not isinstance(self.ik_result, IKResult):
            raise ValueError("ik_result must be an IKResult")

    @property
    def result(self) -> IKResult:
        """Alias for callers that treat the pipeline as a solver."""

        return self.ik_result

    @property
    def configuration(self) -> RobotConfiguration:
        return self.ik_result.configuration

    @property
    def success(self) -> bool:
        return self.ik_result.success

    @property
    def reasons(self) -> tuple[str, ...]:
        return self.ik_result.reasons

    @property
    def diagnostics(self) -> SolverDiagnostics | None:
        return self.ik_result.diagnostics


def _elbow_seed(values: Sequence[float]) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind == "b":
        raise ValueError("elbow_pitch_rad must contain two finite real values")
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "elbow_pitch_rad must contain two finite real values"
        ) from exc
    if result.shape != (2,) or not np.isfinite(result).all():
        raise ValueError("elbow_pitch_rad must contain two finite real values")
    return result


def solve_ground_aligned_wrists(
    ik: WristAxisAlignmentIK,
    q_sdk: RobotConfiguration | Sequence[float],
    imu_wxyz: Sequence[float],
    *,
    elbow_pitch_rad: Sequence[float] | None = DEFAULT_ELBOW_PITCH_RAD,
) -> GroundAlignedWristSolution:
    """Solve IGRIS wrist joints against the ground normal from an IMU pose.

    This function has no DDS, Viser, or LowCmd dependency. It seeds only the
    two elbow pitches when ``elbow_pitch_rad`` is provided. Passing ``None``
    preserves the measured elbow pitches. ``WristAxisAlignmentIK`` modifies
    only the six wrist joints and returns every stage required for diagnostics
    or display. It never publishes the returned configuration to a robot.
    """

    if not isinstance(ik, WristAxisAlignmentIK):
        raise ValueError("ik must be a WristAxisAlignmentIK")
    measured = (
        q_sdk
        if isinstance(q_sdk, RobotConfiguration)
        else RobotConfiguration.from_sdk(q_sdk)
    )
    seed_q = measured.q_sdk.copy()
    if elbow_pitch_rad is not None:
        seed_q[list(ELBOW_SDK_INDICES)] = _elbow_seed(elbow_pitch_rad)
    seed_configuration = RobotConfiguration.from_sdk(seed_q)
    seed_hands = ik.forward(seed_configuration)
    target_hands = ground_normal_hand_root_targets(
        seed_hands,
        pelvis_wxyz=imu_wxyz,
    )
    ik_result = ik.solve(
        seed_configuration,
        target_hands.left,
        target_hands.right,
    )
    solved_hands = ik.forward(ik_result.configuration)
    return GroundAlignedWristSolution(
        seed_configuration=seed_configuration,
        seed_hands=seed_hands,
        target_hands=target_hands,
        ik_result=ik_result,
        solved_hands=solved_hands,
    )
