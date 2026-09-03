"""Pelvis-frame torso and bimanual IK for the IGRIS upper body."""

from __future__ import annotations

import math
import time
from typing import Sequence

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as np
import pyroki as pk

from igris_pyroki.assets import load_default_pose
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import (
    ARM_SDK_INDICES,
    UPPER_BODY_FIXED_SDK_INDICES,
    UPPER_BODY_SDK_INDICES,
    WAIST_SDK_INDICES,
)
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.result import (
    UpperBodyDiagnostics,
    UpperBodyIKResult,
)
from igris_pyroki.solver import _collision_model, load_pyroki_urdf
from igris_pyroki.joint_map import IgrisJointMap


@jdc.pytree_dataclass
class UpperBodySolverConfig:
    position_weight: jdc.Static[float] = 50.0
    orientation_weight: jdc.Static[float] = 10.0
    waist_rest_weight: jdc.Static[float] = 0.1
    arm_rest_weight: jdc.Static[float] = 0.15
    fixed_joint_weight: jdc.Static[float] = 1000.0
    collision_margin_m: jdc.Static[float] = 0.005
    collision_weight: jdc.Static[float] = 2.0
    max_torso_position_error_m: jdc.Static[float] = 0.008
    max_torso_orientation_error_rad: jdc.Static[float] = 0.08
    max_hand_position_error_m: jdc.Static[float] = 0.008
    max_hand_orientation_error_rad: jdc.Static[float] = 0.08


@jdc.pytree_dataclass
class RealtimeUpperBodySolverConfig(UpperBodySolverConfig):
    """Bounded iteration budgets for staged waist and bimanual IK."""

    waist_max_iterations: jdc.Static[int] = 2
    arm_max_iterations: jdc.Static[int] = 3


@jdc.jit
def _solve_upper_jax(
    robot: pk.Robot,
    collision: pk.collision.RobotCollision,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_link_indices: jax.Array,
    rest_pose: jax.Array,
    rest_weights: jax.Array,
    config: UpperBodySolverConfig,
) -> jax.Array:
    JointVar = robot.joint_var_cls
    joint_var = JointVar(0)
    target_pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target_wxyz), target_position
    )
    costs = [
        pk.costs.pose_cost_analytic_jac(
            jax.tree.map(lambda value: value[None], robot),
            JointVar(jnp.zeros(target_pose.get_batch_axes(), dtype=jnp.int32)),
            target_pose,
            target_link_indices,
            pos_weight=config.position_weight,
            ori_weight=config.orientation_weight,
        ),
        pk.costs.rest_cost(joint_var, rest_pose=rest_pose, weight=rest_weights),
        pk.costs.limit_constraint(robot, joint_var),
        pk.costs.self_collision_cost(
            robot,
            collision,
            joint_var,
            margin=config.collision_margin_m,
            weight=config.collision_weight,
        ),
    ]
    solution = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([joint_var.with_value(rest_pose)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
        )
    )
    return solution[joint_var]


@jdc.jit
def _solve_realtime_stage_jax(
    robot: pk.Robot,
    collision: pk.collision.RobotCollision,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_link_indices: jax.Array,
    initial_pose: jax.Array,
    rest_pose: jax.Array,
    rest_weights: jax.Array,
    joint_mask: jax.Array,
    config: RealtimeUpperBodySolverConfig,
    max_iterations: jdc.Static[int],
    include_collision: jdc.Static[bool],
) -> jax.Array:
    JointVar = robot.joint_var_cls
    joint_var = JointVar(0)
    target_pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target_wxyz), target_position
    )
    batched_joint_mask = jnp.broadcast_to(
        joint_mask,
        target_pose.get_batch_axes() + joint_mask.shape,
    )
    costs = [
        pk.costs.pose_cost_analytic_jac(
            jax.tree.map(lambda value: value[None], robot),
            JointVar(jnp.zeros(target_pose.get_batch_axes(), dtype=jnp.int32)),
            target_pose,
            target_link_indices,
            pos_weight=config.position_weight,
            ori_weight=config.orientation_weight,
            joint_mask=batched_joint_mask,
        ),
        pk.costs.rest_cost(joint_var, rest_pose=rest_pose, weight=rest_weights),
        pk.costs.limit_constraint(robot, joint_var),
    ]
    if include_collision:
        costs.append(
            pk.costs.self_collision_cost(
                robot,
                collision,
                joint_var,
                margin=config.collision_margin_m,
                weight=config.collision_weight,
            )
        )
    solution = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[joint_var])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([joint_var.with_value(initial_pose)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=max_iterations,
                gradient_tolerance_start_step=min(3, max_iterations),
            ),
        )
    )
    return solution[joint_var]


def _configuration(
    value: RobotConfiguration | Sequence[float],
) -> RobotConfiguration:
    return value if isinstance(value, RobotConfiguration) else RobotConfiguration.from_sdk(value)


class UpperBodyIK:
    """Solve waist and both arms while preserving legs and neck exactly."""

    def __init__(self, config: UpperBodySolverConfig = UpperBodySolverConfig()) -> None:
        self.config = config
        self.urdf = load_pyroki_urdf()
        q_default_sdk = load_default_pose().q_sdk
        initial_names = tuple(
            joint.name
            for joint in self.urdf.robot.joints
            if joint.type not in ("fixed", "floating", "planar")
            and joint.mimic is None
        )
        self.mapping = IgrisJointMap.from_pyroki_names(initial_names)
        q_default = self.mapping.sdk_to_pyroki(q_default_sdk)
        self.robot = pk.Robot.from_urdf(self.urdf, default_joint_cfg=q_default)
        self.mapping = IgrisJointMap.from_pyroki_names(self.robot.joints.actuated_names)
        q_default = self.mapping.sdk_to_pyroki(q_default_sdk)
        self.robot = pk.Robot.from_urdf(self.urdf, default_joint_cfg=q_default)
        self.collision = _collision_model(self.urdf)
        self._target_indices = np.asarray(
            [
                self.robot.links.names.index("torso"),
                self.robot.links.names.index("l_hand_root"),
                self.robot.links.names.index("r_hand_root"),
            ],
            dtype=np.int32,
        )
        self._controlled_pyroki_indices = self.mapping.sdk_to_pyroki_indices[
            UPPER_BODY_SDK_INDICES
        ]
        rest_weights = np.full(
            len(self.mapping.pyroki_joint_names), config.fixed_joint_weight
        )
        rest_weights[self.mapping.sdk_to_pyroki_indices[UPPER_BODY_SDK_INDICES[:3]]] = (
            config.waist_rest_weight
        )
        rest_weights[self.mapping.sdk_to_pyroki_indices[UPPER_BODY_SDK_INDICES[3:]]] = (
            config.arm_rest_weight
        )
        self._rest_weights = rest_weights
        self._last_q = q_default.copy()
        self.sdk_limits = self._sdk_limits()

    def reset(self, q_sdk: RobotConfiguration | Sequence[float] | None = None) -> None:
        """Reset temporal warm-start state without changing solver configuration."""
        configuration = self.default_configuration() if q_sdk is None else _configuration(q_sdk)
        self._last_q = self.mapping.sdk_to_pyroki(configuration.q_sdk)

    @staticmethod
    def default_configuration() -> RobotConfiguration:
        return load_default_pose()

    def _sdk_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower_pyroki = np.asarray(self.robot.joints.lower_limits)
        upper_pyroki = np.asarray(self.robot.joints.upper_limits)
        lower = lower_pyroki[self.mapping.sdk_to_pyroki_indices].copy()
        upper = upper_pyroki[self.mapping.sdk_to_pyroki_indices].copy()
        lower.setflags(write=False)
        upper.setflags(write=False)
        return lower, upper

    def to_pyroki(self, q_sdk: RobotConfiguration | Sequence[float]) -> np.ndarray:
        return self.mapping.sdk_to_pyroki(_configuration(q_sdk).q_sdk)

    def forward(self, q_sdk: RobotConfiguration | Sequence[float]) -> UpperBodyPoses:
        fk = np.asarray(
            self.robot.forward_kinematics(jnp.asarray(self.to_pyroki(q_sdk)))
        )
        poses = tuple(
            Pose(position=fk[index, 4:], wxyz=fk[index, :4])
            for index in self._target_indices
        )
        return UpperBodyPoses(torso=poses[0], left=poses[1], right=poses[2])

    def warmup(self, q_sdk: RobotConfiguration | Sequence[float]) -> None:
        configuration = _configuration(q_sdk)
        self.solve(configuration, self.forward(configuration))

    @staticmethod
    def _orientation_error(actual: np.ndarray, target: np.ndarray) -> float:
        dot = float(np.clip(abs(np.dot(actual, target)), -1.0, 1.0))
        return 2.0 * math.acos(dot)

    def solve(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        targets: UpperBodyPoses,
    ) -> UpperBodyIKResult:
        if not isinstance(targets, UpperBodyPoses):
            raise ValueError("targets must be an UpperBodyPoses value")
        started = time.perf_counter()
        configuration = _configuration(q_sdk)
        q_seed = self.mapping.sdk_to_pyroki(configuration.q_sdk)
        rest = q_seed.copy()
        rest[self._controlled_pyroki_indices] = self._last_q[
            self._controlled_pyroki_indices
        ]
        target_values = (targets.torso, targets.left, targets.right)
        q_solved = np.array(
            _solve_upper_jax(
                self.robot,
                self.collision,
                jnp.asarray(np.stack([pose.wxyz for pose in target_values])),
                jnp.asarray(np.stack([pose.position for pose in target_values])),
                jnp.asarray(self._target_indices),
                jnp.asarray(rest),
                jnp.asarray(self._rest_weights),
                self.config,
            ),
            dtype=np.float64,
            copy=True,
        )
        fixed_pyroki = self.mapping.sdk_to_pyroki_indices[UPPER_BODY_FIXED_SDK_INDICES]
        q_solved[fixed_pyroki] = q_seed[fixed_pyroki]
        q_solved[self.mapping.hand_to_pyroki_indices] = 0.0
        solved_body = q_solved[self.mapping.sdk_to_pyroki_indices]
        q_out = configuration.q_sdk.copy()
        lower, upper = self.sdk_limits
        q_out[UPPER_BODY_SDK_INDICES] = np.clip(
            solved_body[UPPER_BODY_SDK_INDICES],
            lower[UPPER_BODY_SDK_INDICES],
            upper[UPPER_BODY_SDK_INDICES],
        )
        q_solved = self.mapping.sdk_to_pyroki(q_out)

        fk = np.asarray(self.robot.forward_kinematics(jnp.asarray(q_solved)))
        actual = tuple(
            Pose(position=fk[index, 4:], wxyz=fk[index, :4])
            for index in self._target_indices
        )
        position_errors = tuple(
            float(np.linalg.norm(value.position - target.position))
            for value, target in zip(actual, target_values, strict=True)
        )
        orientation_errors = tuple(
            self._orientation_error(value.wxyz, target.wxyz)
            for value, target in zip(actual, target_values, strict=True)
        )
        distances = np.asarray(
            self.collision.compute_self_collision_distance(
                self.robot, jnp.asarray(q_solved)
            )
        )
        min_distance = float(np.min(distances)) if distances.size else math.inf
        collision_free = min_distance >= -1e-5
        reasons: list[str] = []
        if position_errors[0] > self.config.max_torso_position_error_m:
            reasons.append("torso_position_residual")
        if orientation_errors[0] > self.config.max_torso_orientation_error_rad:
            reasons.append("torso_orientation_residual")
        if max(position_errors[1:]) > self.config.max_hand_position_error_m:
            reasons.append("hand_position_residual")
        if max(orientation_errors[1:]) > self.config.max_hand_orientation_error_rad:
            reasons.append("hand_orientation_residual")
        if not collision_free:
            reasons.append("self_collision")
        if not reasons:
            self._last_q = q_solved.copy()
        diagnostics = UpperBodyDiagnostics(
            solve_time_s=time.perf_counter() - started,
            torso_position_error_m=position_errors[0],
            torso_orientation_error_rad=orientation_errors[0],
            left_position_error_m=position_errors[1],
            right_position_error_m=position_errors[2],
            left_orientation_error_rad=orientation_errors[1],
            right_orientation_error_rad=orientation_errors[2],
            min_collision_distance_m=min_distance,
        )
        return UpperBodyIKResult(
            configuration=RobotConfiguration.from_sdk(q_out),
            success=not reasons,
            collision_free=collision_free,
            reasons=tuple(reasons),
            diagnostics=diagnostics,
        )


class RealtimeUpperBodyIK(UpperBodyIK):
    """Bounded two-stage waist then bimanual IK for live tracker input."""

    def __init__(
        self,
        config: RealtimeUpperBodySolverConfig = RealtimeUpperBodySolverConfig(),
    ) -> None:
        if config.waist_max_iterations <= 0 or config.arm_max_iterations <= 0:
            raise ValueError("realtime iteration budgets must be positive")
        super().__init__(config)
        self.config = config
        joint_count = len(self.mapping.pyroki_joint_names)
        waist_pyroki = self.mapping.sdk_to_pyroki_indices[WAIST_SDK_INDICES]
        arm_pyroki = self.mapping.sdk_to_pyroki_indices[ARM_SDK_INDICES]
        self._waist_mask = np.zeros(joint_count, dtype=np.float64)
        self._waist_mask[waist_pyroki] = 1.0
        self._arm_mask = np.zeros(joint_count, dtype=np.float64)
        self._arm_mask[arm_pyroki] = 1.0
        self._waist_rest_weights = np.full(joint_count, config.fixed_joint_weight)
        self._waist_rest_weights[waist_pyroki] = config.waist_rest_weight
        self._arm_rest_weights = np.full(joint_count, config.fixed_joint_weight)
        self._arm_rest_weights[arm_pyroki] = config.arm_rest_weight

    def solve(
        self,
        q_sdk: RobotConfiguration | Sequence[float],
        targets: UpperBodyPoses,
    ) -> UpperBodyIKResult:
        if not isinstance(targets, UpperBodyPoses):
            raise ValueError("targets must be an UpperBodyPoses value")
        started = time.perf_counter()
        configuration = _configuration(q_sdk)
        q_seed = self.mapping.sdk_to_pyroki(configuration.q_sdk)
        waist_pyroki = self.mapping.sdk_to_pyroki_indices[WAIST_SDK_INDICES]
        arm_pyroki = self.mapping.sdk_to_pyroki_indices[ARM_SDK_INDICES]

        waist_rest = q_seed.copy()
        waist_rest[waist_pyroki] = self._last_q[waist_pyroki]
        q_waist = np.asarray(
            _solve_realtime_stage_jax(
                self.robot,
                self.collision,
                jnp.asarray(targets.torso.wxyz[None]),
                jnp.asarray(targets.torso.position[None]),
                jnp.asarray(self._target_indices[:1]),
                jnp.asarray(waist_rest),
                jnp.asarray(waist_rest),
                jnp.asarray(self._waist_rest_weights),
                jnp.asarray(self._waist_mask),
                self.config,
                self.config.waist_max_iterations,
                False,
            ),
            dtype=np.float64,
        ).copy()
        q_waist[np.setdiff1d(np.arange(q_waist.size), waist_pyroki)] = q_seed[
            np.setdiff1d(np.arange(q_seed.size), waist_pyroki)
        ]

        arm_rest = q_waist.copy()
        arm_rest[arm_pyroki] = self._last_q[arm_pyroki]
        hands = (targets.left, targets.right)
        q_solved = np.asarray(
            _solve_realtime_stage_jax(
                self.robot,
                self.collision,
                jnp.asarray(np.stack([pose.wxyz for pose in hands])),
                jnp.asarray(np.stack([pose.position for pose in hands])),
                jnp.asarray(self._target_indices[1:]),
                jnp.asarray(arm_rest),
                jnp.asarray(arm_rest),
                jnp.asarray(self._arm_rest_weights),
                jnp.asarray(self._arm_mask),
                self.config,
                self.config.arm_max_iterations,
                True,
            ),
            dtype=np.float64,
        ).copy()
        fixed_arm_stage = np.setdiff1d(np.arange(q_solved.size), arm_pyroki)
        q_solved[fixed_arm_stage] = q_waist[fixed_arm_stage]
        q_solved[self.mapping.hand_to_pyroki_indices] = 0.0

        solved_body = q_solved[self.mapping.sdk_to_pyroki_indices]
        q_candidate = configuration.q_sdk.copy()
        lower, upper = self.sdk_limits
        q_candidate[UPPER_BODY_SDK_INDICES] = np.clip(
            solved_body[UPPER_BODY_SDK_INDICES],
            lower[UPPER_BODY_SDK_INDICES],
            upper[UPPER_BODY_SDK_INDICES],
        )
        q_solved = self.mapping.sdk_to_pyroki(q_candidate)
        target_values = (targets.torso, targets.left, targets.right)
        fk = np.asarray(self.robot.forward_kinematics(jnp.asarray(q_solved)))
        actual = tuple(
            Pose(position=fk[index, 4:], wxyz=fk[index, :4])
            for index in self._target_indices
        )
        position_errors = tuple(
            float(np.linalg.norm(value.position - target.position))
            for value, target in zip(actual, target_values, strict=True)
        )
        orientation_errors = tuple(
            self._orientation_error(value.wxyz, target.wxyz)
            for value, target in zip(actual, target_values, strict=True)
        )
        distances = np.asarray(
            self.collision.compute_self_collision_distance(
                self.robot, jnp.asarray(q_solved)
            )
        )
        min_distance = float(np.min(distances)) if distances.size else math.inf
        collision_free = min_distance >= -1e-5
        reasons: list[str] = []
        if position_errors[0] > self.config.max_torso_position_error_m:
            reasons.append("torso_position_residual")
        if orientation_errors[0] > self.config.max_torso_orientation_error_rad:
            reasons.append("torso_orientation_residual")
        if max(position_errors[1:]) > self.config.max_hand_position_error_m:
            reasons.append("hand_position_residual")
        if max(orientation_errors[1:]) > self.config.max_hand_orientation_error_rad:
            reasons.append("hand_orientation_residual")
        if not collision_free:
            reasons.append("self_collision")

        if reasons:
            q_return = configuration.q_sdk.copy()
            previous_body = self._last_q[self.mapping.sdk_to_pyroki_indices]
            q_return[UPPER_BODY_SDK_INDICES] = previous_body[UPPER_BODY_SDK_INDICES]
        else:
            self._last_q = q_solved.copy()
            q_return = q_candidate
        diagnostics = UpperBodyDiagnostics(
            solve_time_s=time.perf_counter() - started,
            torso_position_error_m=position_errors[0],
            torso_orientation_error_rad=orientation_errors[0],
            left_position_error_m=position_errors[1],
            right_position_error_m=position_errors[2],
            left_orientation_error_rad=orientation_errors[1],
            right_orientation_error_rad=orientation_errors[2],
            min_collision_distance_m=min_distance,
        )
        return UpperBodyIKResult(
            configuration=RobotConfiguration.from_sdk(q_return),
            success=not reasons,
            collision_free=collision_free,
            reasons=tuple(reasons),
            diagnostics=diagnostics,
        )
