"""Offline arm-only multi-start IK. Seeds are optimizer guesses, never motions."""
import time

import jax.numpy as jnp
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES
from igris_pyroki.solver import BimanualIK, _solve_jax


def arm_seed_bank(configuration, limits):
    """16 deterministic shoulder/elbow guesses, including asymmetric branches.

    Wrist joints remain at the reference in the guesses but all 14 arm joints
    are optimized. Fixed joints are unchanged, even when outside arm limits.
    """
    lower, upper = limits
    seeds, seen = [], {configuration.q_sdk.tobytes()}
    # pitch, outward roll, yaw, elbow; signs here are joint coordinates,
    # not a claim about Cartesian elbow displacement.
    for scale in (1., 2.):
        for pitch, roll, yaw, elbow in (
            (-20, 15, 25, 20), (-20, 15, -25, 20),
            (20, 15, 25, -20), (20, 15, -25, -20),
            (-20, -15, 25, 20), (20, -15, -25, -20),
            (-20, 15, 25, -20), (20, 15, -25, 20),
        ):
            q = configuration.q_sdk.copy()
            delta = np.deg2rad([pitch, roll, yaw, elbow]) * scale
            q[15:19] += delta
            q[22:26] += delta * [1, -1, -1, 1]
            # Last two patterns also explore left/right asymmetric pitch.
            if (pitch, roll, yaw, elbow) in ((-20,15,25,-20), (20,15,-25,20)):
                q[22] -= 2 * delta[0]
            q[ARM_SDK_INDICES] = np.clip(q[ARM_SDK_INDICES],
                lower[ARM_SDK_INDICES], upper[ARM_SDK_INDICES])
            if q.tobytes() not in seen:
                seen.add(q.tobytes())
                seeds.append(RobotConfiguration(q))
    return tuple(seeds)


class ArmMultistartIK(BimanualIK):
    """Lazy candidates; BoxSkillSession must validate every connecting segment.

    The rest/continuity cost always references the last accepted configuration,
    independently of the optimizer's starting guess. No threshold relaxation.
    """
    def solve_seeded(self, configuration, left, right, *, initial):
        started = time.perf_counter()
        rest = self.to_pyroki(configuration)
        guess = rest.copy()
        guess[self._arm_pyroki_indices] = self.to_pyroki(initial)[self._arm_pyroki_indices]
        solved = np.array(_solve_jax(self.robot, self.collision,
            jnp.asarray(np.stack((left.wxyz, right.wxyz))),
            jnp.asarray(np.stack((left.position, right.position))),
            jnp.asarray(self._target_indices), jnp.asarray(rest),
            jnp.asarray(self._rest_weights), self.config, jnp.asarray(guess)), copy=True)
        return self._build_result(configuration=configuration, q_seed=rest,
            q_solved=solved, left=left, right=right, started=started)

    def solve_candidates(self, configuration, left, right):
        self.reset(configuration)
        yield self.solve(configuration, left, right)
        for initial in arm_seed_bank(configuration, self.sdk_limits):
            yield self.solve_seeded(configuration, left, right, initial=initial)
