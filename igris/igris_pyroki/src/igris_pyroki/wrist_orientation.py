"""Orientation-only bilateral IK restricted to six wrist joints."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as np
import pyroki as pk

from igris_pyroki._rigid import rotate_vector
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import WRIST_SDK_INDICES
from igris_pyroki.result import IKResult, SolverDiagnostics
from igris_pyroki.solver_interfaces import WristOrientationSolver, WristAxisAlignmentSolver
from igris_pyroki.solver import (
    BimanualIK,
    RealtimeBimanualSolverConfig,
    _configuration,
    _solve_realtime_bimanual_jax,
)


def _hand_y_axis_residual(
    values,
    robot,
    joint_var,
    target_axes,
    target_link_indices,
    rest_pose,
    joint_mask,
    weight,
):
    joint_cfg = values[joint_var]
    masked_cfg = rest_pose + (joint_cfg - rest_pose) * joint_mask
    fk = robot.forward_kinematics(masked_cfg)
    actual_wxyz = fk[target_link_indices, :4]
    local_y = jnp.broadcast_to(
        jnp.asarray([0.0, 1.0, 0.0]), target_axes.shape
    )
    actual_axes = jaxlie.SO3(actual_wxyz).apply(local_y)
    return ((actual_axes - target_axes) * weight).flatten()


_hand_y_axis_cost = jaxls.Cost.factory(
    _hand_y_axis_residual,
    name="hand_y_axis_residual",
)


@jdc.jit
def _solve_wrist_axis_alignment_jax(
    robot,
    collision,
    target_wxyz,
    target_link_indices,
    rest_pose,
    rest_weights,
    joint_mask,
    config,
):
    JointVar = robot.joint_var_cls
    joint_var = JointVar(0)
    local_y = jnp.broadcast_to(
        jnp.asarray([0.0, 1.0, 0.0]), target_wxyz.shape[:-1] + (3,)
    )
    target_axes = jaxlie.SO3(target_wxyz).apply(local_y)
    costs = [
        _hand_y_axis_cost(
            robot,
            joint_var,
            target_axes,
            target_link_indices,
            rest_pose,
            joint_mask,
            config.orientation_weight,
        ),
        pk.costs.rest_cost(
            joint_var, rest_pose=rest_pose, weight=rest_weights
        ),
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
            initial_vals=jaxls.VarValues.make(
                [joint_var.with_value(rest_pose)]
            ),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=config.max_iterations,
                gradient_tolerance_start_step=min(3, config.max_iterations),
            ),
        )
    )
    return solution[joint_var]


@jdc.pytree_dataclass
class WristOrientationSolverConfig(RealtimeBimanualSolverConfig):
    """Orientation-only wrist solver limits and acceptance thresholds."""

    position_weight: jdc.Static[float] = 0.0
    orientation_weight: jdc.Static[float] = 10.0
    max_position_error_m: jdc.Static[float] = 1.0e6
    max_orientation_error_rad: jdc.Static[float] = 0.08
    max_iterations: jdc.Static[int] = 10


class WristOrientationIK(BimanualIK):
    """Solve hand-root orientation while preserving all non-wrist SDK joints."""

    def __init__(
        self, config: WristOrientationSolverConfig = WristOrientationSolverConfig()
    ) -> None:
        if not isinstance(config, WristOrientationSolverConfig):
            raise ValueError("config must be a WristOrientationSolverConfig")
        super().__init__(config)
        self._wrist_pyroki_indices = self.mapping.sdk_to_pyroki_indices[
            WRIST_SDK_INDICES
        ]
        self._arm_pyroki_indices = self._wrist_pyroki_indices
        wrist_mask = np.zeros(len(self.mapping.pyroki_joint_names))
        wrist_mask[self._wrist_pyroki_indices] = 1.0
        self._wrist_mask = wrist_mask
        rest_weights = np.full(
            len(self.mapping.pyroki_joint_names), config.fixed_joint_weight
        )
        rest_weights[self._wrist_pyroki_indices] = config.arm_rest_weight
        self._rest_weights = rest_weights

    def _optimize(self, *, target_wxyz, target_position, rest):
        solved = _solve_realtime_bimanual_jax(
            self.robot,
            self.collision,
            target_wxyz,
            target_position,
            jnp.asarray(self._target_indices),
            rest,
            jnp.asarray(self._rest_weights),
            jnp.asarray(self._wrist_mask),
            self.config,
        )
        mask = jnp.asarray(self._wrist_mask, dtype=bool)
        return jnp.where(mask, solved, rest)

    def solve(self, q_sdk, left, right) -> IKResult:
        configuration = _configuration(q_sdk)
        result = super().solve(configuration, left, right)
        q_out = result.q_sdk.copy()
        fixed = np.ones(len(configuration.q_sdk), dtype=bool)
        fixed[WRIST_SDK_INDICES] = False
        q_out[fixed] = configuration.q_sdk[fixed]
        return IKResult(
            configuration=RobotConfiguration.from_sdk(q_out),
            success=result.success,
            collision_free=result.collision_free,
            reasons=result.reasons,
            diagnostics=result.diagnostics,
        )


class WristAxisAlignmentIK(WristOrientationIK):
    """Align only hand-root +Y, leaving rotation about that axis free."""

    def _optimize(self, *, target_wxyz, target_position, rest):
        del target_position
        solved = _solve_wrist_axis_alignment_jax(
            self.robot,
            self.collision,
            target_wxyz,
            jnp.asarray(self._target_indices),
            rest,
            jnp.asarray(self._rest_weights),
            jnp.asarray(self._wrist_mask),
            self.config,
        )
        mask = jnp.asarray(self._wrist_mask, dtype=bool)
        return jnp.where(mask, solved, rest)

    @staticmethod
    def _axis_error(actual, target) -> float:
        actual_y = rotate_vector(actual, [0.0, 1.0, 0.0])
        target_y = rotate_vector(target, [0.0, 1.0, 0.0])
        return math.acos(float(np.clip(actual_y @ target_y, -1.0, 1.0)))

    def solve(self, q_sdk, left, right) -> IKResult:
        result = super().solve(q_sdk, left, right)
        actual = self.forward(result.configuration)
        axis_errors = (
            self._axis_error(actual.left.wxyz, left.wxyz),
            self._axis_error(actual.right.wxyz, right.wxyz),
        )
        reasons = [
            reason for reason in result.reasons
            if reason != "orientation_residual"
        ]
        if max(axis_errors) > self.config.max_orientation_error_rad:
            reasons.append("axis_residual")
        diagnostics = SolverDiagnostics(
            solve_time_s=result.diagnostics.solve_time_s,
            left_position_error_m=result.diagnostics.left_position_error_m,
            right_position_error_m=result.diagnostics.right_position_error_m,
            left_orientation_error_rad=axis_errors[0],
            right_orientation_error_rad=axis_errors[1],
            min_collision_distance_m=result.diagnostics.min_collision_distance_m,
        )
        success = not reasons
        if success:
            self._last_q = self.to_pyroki(result.configuration)
        return IKResult(
            configuration=result.configuration,
            success=success,
            collision_free=result.collision_free,
            reasons=tuple(reasons),
            diagnostics=diagnostics,
        )


WristOrientationSolver.register(WristOrientationIK)
WristAxisAlignmentSolver.register(WristAxisAlignmentIK)
