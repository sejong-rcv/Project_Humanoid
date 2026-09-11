"""Opt-in torso-relative posterior/outward elbow bias for bimanual box IK."""
from dataclasses import replace
import jax.numpy as jnp
import numpy as np
from igris_pyroki._rigid import rotate_vector
from igris_pyroki.solver import BimanualIK, SolverConfig, _solve_elbow_outward_jax


def rearward_targets(elbows, torso_wxyz, rearward_m, outward_m):
    offsets = np.asarray([rearward_m, outward_m], dtype=float)
    elbows = np.asarray(elbows, dtype=float)
    if (not np.isfinite(offsets).all() or np.any(offsets < 0)
            or elbows.shape != (2,3) or not np.isfinite(elbows).all()):
        raise ValueError("elbows and nonnegative offsets must be finite")
    back = rotate_vector(torso_wxyz, [-1,0,0])
    left = rotate_vector(torso_wxyz, [0,1,0])
    axes = np.array([[back, left], [back, -left]])
    return axes, np.sum(elbows[:,None,:]*axes, axis=-1) + offsets


class RearwardBimanualIK(BimanualIK):
    """Hand pose remains primary; posterior elbow coordinates are soft targets.

    No new joint ownership. Always recheck transition paths and grasp closure
    before using these candidates. Does not alter the default BimanualIK.
    """
    def __init__(self, config=SolverConfig()):
        super().__init__(replace(config, elbow_outward_weight=5.0, elbow_max_iterations=50))
        self._projection_axes = None
        self._projection_targets = None

    def set_rearward_reference(self, configuration, *, rearward_m, outward_m):
        fk = np.asarray(self.robot.forward_kinematics(self.to_pyroki(configuration)))
        torso = self.forward_upper_body(configuration).torso
        self._projection_axes, self._projection_targets = rearward_targets(
            fk[self._elbow_link_indices,4:], torso.wxyz, rearward_m, outward_m)
        self.reset(configuration)

    def elbow_projection(self, configuration):
        if self._projection_axes is None:
            raise ValueError("rearward reference required")
        fk = np.asarray(self.robot.forward_kinematics(self.to_pyroki(configuration)))
        return np.sum(fk[self._elbow_link_indices,4:][:,None,:]*self._projection_axes, axis=-1)

    def _optimize(self, *, target_wxyz, target_position, rest):
        if self._projection_axes is None:
            raise ValueError("rearward reference required")
        return _solve_elbow_outward_jax(self.robot, self.collision,
            target_wxyz, target_position, jnp.asarray(self._target_indices),
            jnp.asarray(self._elbow_link_indices), jnp.asarray(self._projection_targets),
            rest, jnp.asarray(self._rest_weights), self.config,
            jnp.asarray(self._projection_axes))
