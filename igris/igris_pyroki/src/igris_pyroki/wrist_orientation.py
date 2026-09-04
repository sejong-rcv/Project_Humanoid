"""Orientation-only bilateral IK restricted to six wrist joints."""

from __future__ import annotations

import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import WRIST_SDK_INDICES
from igris_pyroki.result import IKResult
from igris_pyroki.solver import (
    BimanualIK,
    RealtimeBimanualSolverConfig,
    _configuration,
    _solve_realtime_bimanual_jax,
)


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
