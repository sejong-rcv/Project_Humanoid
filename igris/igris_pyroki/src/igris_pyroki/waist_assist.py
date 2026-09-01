"""Reach-dependent waist assistance for bimanual hand targets."""

from __future__ import annotations

import math
import time
from typing import Sequence

import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, UPPER_BODY_FIXED_SDK_INDICES
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.result import WaistAssistDiagnostics, WaistAssistIKResult
from igris_pyroki.upper_body import (
    RealtimeUpperBodySolverConfig,
    UpperBodyIK,
    _configuration,
    _solve_realtime_stage_jax,
)
from igris_pyroki.workspace import FixedWaistWorkspace


@jdc.pytree_dataclass
class WaistAssistConfig(RealtimeUpperBodySolverConfig):
    """Policy and solver weights for arm-first waist assistance."""

    pitch_activation_start: jdc.Static[float] = 0.75
    pitch_activation_full: jdc.Static[float] = 0.90
    yaw_follow_gain: jdc.Static[float] = 0.35
    yaw_rest_weight: jdc.Static[float] = 2.0
    pitch_rest_weight_locked: jdc.Static[float] = 1000.0
    pitch_rest_weight_active: jdc.Static[float] = 0.05
    arm_max_iterations: jdc.Static[int] = 8

    def pitch_assistance(self, reach_ratio: float) -> float:
        """Return a smooth pitch blend in ``[0, 1]`` for a reach ratio."""

        span = self.pitch_activation_full - self.pitch_activation_start
        if span <= 0.0:
            raise ValueError("pitch activation start must be below full")
        normalized = min(
            1.0,
            max(0.0, (float(reach_ratio) - self.pitch_activation_start) / span),
        )
        return normalized * normalized * (3.0 - 2.0 * normalized)


class WaistAssistedBimanualIK(UpperBodyIK):
    """Solve both hands with arm-first yaw/pitch waist assistance."""

    def __init__(self, config: WaistAssistConfig = WaistAssistConfig()) -> None:
        super().__init__(config)
        self.config = config
        self.workspace = FixedWaistWorkspace.igris_default()
        joint_count = len(self.mapping.pyroki_joint_names)
        self._arm_pyroki = self.mapping.sdk_to_pyroki_indices[ARM_SDK_INDICES]
        self._yaw_pyroki = int(self.mapping.sdk_to_pyroki_indices[0])
        self._roll_pyroki = int(self.mapping.sdk_to_pyroki_indices[1])
        self._pitch_pyroki = int(self.mapping.sdk_to_pyroki_indices[2])
        self._hand_target_indices = self._target_indices[1:]

        self._arm_mask = np.zeros(joint_count, dtype=np.float64)
        self._arm_mask[self._arm_pyroki] = 1.0
        self._arm_rest_weights = np.full(joint_count, config.fixed_joint_weight)
        self._arm_rest_weights[self._arm_pyroki] = config.arm_rest_weight

    def forward(
        self, q_sdk: RobotConfiguration | Sequence[float]
    ) -> HandPoses:
        upper = super().forward(q_sdk)
        return HandPoses(left=upper.left, right=upper.right)

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        configuration = _configuration(q_sdk)
        self.solve(configuration, self.forward(configuration))

    def _reach_ratio(self, targets: HandPoses) -> float:
        ratios = []
        for side, target in (("left", targets.left), ("right", targets.right)):
            arm = self.workspace.sides[side]
            ratios.append(
                float(np.linalg.norm(target.position - arm.shoulder_xyz_m))
                / arm.max_radius_m
            )
        return max(ratios)

    def _yaw_reference(
        self, configuration: RobotConfiguration, targets: HandPoses
    ) -> float:
        current = super().forward(configuration)
        deltas = []
        for source, target in (
            (current.left, targets.left),
            (current.right, targets.right),
        ):
            source_xy = source.position[:2] - current.torso.position[:2]
            target_xy = target.position[:2] - current.torso.position[:2]
            delta = math.atan2(target_xy[1], target_xy[0]) - math.atan2(
                source_xy[1], source_xy[0]
            )
            deltas.append(math.atan2(math.sin(delta), math.cos(delta)))
        # The IGRIS waist-yaw joint is positive in the opposite direction to
        # the pelvis-frame XY polar angle used above.
        return float(configuration.q_sdk[0] - self.config.yaw_follow_gain * np.mean(deltas))

    def solve(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        targets: HandPoses,
    ) -> WaistAssistIKResult:
        if not isinstance(targets, HandPoses):
            raise ValueError("targets must be a HandPoses value")
        started = time.perf_counter()
        configuration = _configuration(q_sdk)
        q_seed = self.mapping.sdk_to_pyroki(configuration.q_sdk)
        hands = (targets.left, targets.right)

        arm_rest = q_seed.copy()
        arm_rest[self._arm_pyroki] = self._last_q[self._arm_pyroki]
        q_arms = np.asarray(
            _solve_realtime_stage_jax(
                self.robot,
                self.collision,
                jnp.asarray(np.stack([pose.wxyz for pose in hands])),
                jnp.asarray(np.stack([pose.position for pose in hands])),
                jnp.asarray(self._hand_target_indices),
                jnp.asarray(arm_rest),
                jnp.asarray(self._arm_rest_weights),
                jnp.asarray(self._arm_mask),
                self.config,
                self.config.arm_max_iterations,
                True,
            ),
            dtype=np.float64,
        ).copy()
        not_arms = np.setdiff1d(np.arange(q_arms.size), self._arm_pyroki)
        q_arms[not_arms] = q_seed[not_arms]

        reach_ratio = self._reach_ratio(targets)
        pitch_assistance = self.config.pitch_assistance(reach_ratio)
        assisted_mask = self._arm_mask.copy()
        assisted_mask[self._yaw_pyroki] = 1.0
        assisted_mask[self._pitch_pyroki] = pitch_assistance
        assisted_weights = self._arm_rest_weights.copy()
        assisted_weights[self._yaw_pyroki] = self.config.yaw_rest_weight
        assisted_weights[self._pitch_pyroki] = (
            self.config.pitch_rest_weight_locked * (1.0 - pitch_assistance)
            + self.config.pitch_rest_weight_active * pitch_assistance
        )
        assisted_rest = q_arms.copy()
        assisted_rest[self._yaw_pyroki] = self._yaw_reference(configuration, targets)
        assisted_rest[self._pitch_pyroki] = q_seed[self._pitch_pyroki]
        q_solved = np.asarray(
            _solve_realtime_stage_jax(
                self.robot,
                self.collision,
                jnp.asarray(np.stack([pose.wxyz for pose in hands])),
                jnp.asarray(np.stack([pose.position for pose in hands])),
                jnp.asarray(self._hand_target_indices),
                jnp.asarray(assisted_rest),
                jnp.asarray(assisted_weights),
                jnp.asarray(assisted_mask),
                self.config,
                self.config.arm_max_iterations,
                True,
            ),
            dtype=np.float64,
        ).copy()

        allowed_pyroki = np.concatenate(
            (self._arm_pyroki, [self._yaw_pyroki, self._pitch_pyroki])
        )
        fixed_pyroki = np.setdiff1d(np.arange(q_solved.size), allowed_pyroki)
        q_solved[fixed_pyroki] = q_seed[fixed_pyroki]
        q_solved[self._roll_pyroki] = q_seed[self._roll_pyroki]
        q_solved[self.mapping.hand_to_pyroki_indices] = 0.0

        solved_body = q_solved[self.mapping.sdk_to_pyroki_indices]
        q_candidate = configuration.q_sdk.copy()
        controlled_sdk = np.concatenate(([0, 2], ARM_SDK_INDICES))
        lower, upper = self.sdk_limits
        q_candidate[controlled_sdk] = np.clip(
            solved_body[controlled_sdk], lower[controlled_sdk], upper[controlled_sdk]
        )
        q_candidate[1] = configuration.q_sdk[1]
        q_candidate[UPPER_BODY_FIXED_SDK_INDICES] = configuration.q_sdk[
            UPPER_BODY_FIXED_SDK_INDICES
        ]
        q_solved = self.mapping.sdk_to_pyroki(q_candidate)

        fk = np.asarray(self.robot.forward_kinematics(jnp.asarray(q_solved)))
        actual = tuple(
            Pose(position=fk[index, 4:], wxyz=fk[index, :4])
            for index in self._hand_target_indices
        )
        position_errors = tuple(
            float(np.linalg.norm(value.position - target.position))
            for value, target in zip(actual, hands, strict=True)
        )
        orientation_errors = tuple(
            self._orientation_error(value.wxyz, target.wxyz)
            for value, target in zip(actual, hands, strict=True)
        )
        distances = np.asarray(
            self.collision.compute_self_collision_distance(
                self.robot, jnp.asarray(q_solved)
            )
        )
        min_distance = float(np.min(distances)) if distances.size else math.inf
        collision_free = min_distance >= -1e-5
        reasons: list[str] = []
        if max(position_errors) > self.config.max_hand_position_error_m:
            reasons.append("hand_position_residual")
        if max(orientation_errors) > self.config.max_hand_orientation_error_rad:
            reasons.append("hand_orientation_residual")
        if not collision_free:
            reasons.append("self_collision")
        if not reasons:
            self._last_q = q_solved.copy()

        diagnostics = WaistAssistDiagnostics(
            solve_time_s=time.perf_counter() - started,
            left_position_error_m=position_errors[0],
            right_position_error_m=position_errors[1],
            left_orientation_error_rad=orientation_errors[0],
            right_orientation_error_rad=orientation_errors[1],
            min_collision_distance_m=min_distance,
            max_reach_ratio=reach_ratio,
            pitch_assistance=pitch_assistance,
            waist_yaw_rad=float(q_candidate[0]),
            waist_pitch_rad=float(q_candidate[2]),
        )
        return WaistAssistIKResult(
            configuration=RobotConfiguration.from_sdk(q_candidate),
            success=not reasons,
            collision_free=collision_free,
            reasons=tuple(reasons),
            diagnostics=diagnostics,
        )
