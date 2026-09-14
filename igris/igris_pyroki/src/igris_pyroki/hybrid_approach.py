"""Read-only CPU direct planning with GPU-batched elbow detour candidates."""
from dataclasses import replace
import time

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.palm_approach import (
    ApproachPlanningTiming, PalmApproachRoute,
    _arm_motion, palm_gap_m, solve_collision_aware_palm_approach,
)
from igris_pyroki.solver import BimanualIK, _solve_elbow_outward_jax


def candidate_offsets(count):
    if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= 64:
        raise ValueError("detour candidate count must be an integer within [2, 64]")
    return np.linspace(0.01, 0.08, count)


@jdc.jit
def _batch_elbows(robot, collision, wxyz, xyz, links, elbows, outward, rests, weights, config):
    return jax.vmap(lambda target, rest: _solve_elbow_outward_jax(
        robot, collision, wxyz, xyz, links, elbows, target, rest, weights, config,
    ))(outward, rests)


def solve_elbow_batch(ik, starts, hands, targets):
    """Independent reset-to-start solves, without changing caller warm state."""
    seeds = np.stack([ik.to_pyroki(start) for start in starts])
    rows = []
    # On the measured 4090 workload, one 16/32-wide solve is slower than
    # successive 8-wide solves. Candidate count and GPU batch width differ.
    for first in range(0, len(starts), 8):
        batch_seeds = seeds[first:first+8]
        batch_targets = targets[first:first+8]
        size = len(batch_seeds)
        batch_seeds = np.pad(batch_seeds, ((0, 8-size), (0, 0)), mode='edge')
        batch_targets = np.pad(batch_targets, ((0, 8-size), (0, 0)), mode='edge')
        rows.append(np.array(_batch_elbows(
            ik.robot, ik.collision,
            jnp.asarray(np.stack([hands.left.wxyz, hands.right.wxyz])),
            jnp.asarray(np.stack([hands.left.position, hands.right.position])),
            jnp.asarray(ik._target_indices), jnp.asarray(ik._elbow_link_indices),
            jnp.asarray(batch_targets), jnp.asarray(batch_seeds),
            jnp.asarray(ik._rest_weights), ik.config,
        ), dtype=np.float64, copy=True)[:size])
    solved = np.concatenate(rows)
    # Do not launch GPU FK/collision kernels per lane or clip raw arm outputs.
    # These are candidates only: CPU validation is mandatory before acceptance.
    return [RobotConfiguration(ik.mapping.pyroki_to_sdk(row, fixed_sdk=start.q_sdk))
            for start, row in zip(starts, solved)]


def validate_candidate(ik, start, q, hands):
    """CPU checks raw SDK joints before the usual result builder can clip them."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (31,) or not np.all(np.isfinite(q)):
        raise ValueError("gpu_candidate_nonfinite_or_shape")
    if not np.array_equal(q[FIXED_SDK_INDICES], start.q_sdk[FIXED_SDK_INDICES]):
        raise ValueError("gpu_candidate_changed_fixed_joints")
    lower, upper = ik.sdk_limits
    if np.any(q[ARM_SDK_INDICES] < lower[ARM_SDK_INDICES]) or np.any(q[ARM_SDK_INDICES] > upper[ARM_SDK_INDICES]):
        raise ValueError("gpu_candidate_joint_limit")
    saved = ik._last_q.copy()
    try:
        return ik._build_result(configuration=start, q_seed=ik.to_pyroki(start),
                                q_solved=ik.to_pyroki(q), left=hands.left, right=hands.right,
                                started=time.perf_counter())
    finally:
        ik._last_q = saved


class HybridPalmApproach:
    """One worker owns this instance. GPU candidates are rechecked on CPU."""

    def __init__(self, cpu_ik, *, candidate_count=16, deadline_s=2.0,
                 max_iterations=16, device=None):
        self.offsets = candidate_offsets(candidate_count)
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not np.isfinite(deadline_s) or deadline_s <= 0:
            raise ValueError("deadline_s must be finite and positive")
        self.cpu = jax.devices("cpu")[0]
        self.gpu = device if device is not None else jax.devices("gpu")[0]
        self.ik = cpu_ik
        self.deadline_s = deadline_s
        self.spheres = cpu_ik.collision_spheres
        self.primitives = cpu_ik.collision_primitives
        with jax.default_device(self.gpu):
            self.gpu_ik = BimanualIK(replace(cpu_ik.config, elbow_max_iterations=max_iterations))
            self.gpu_ik.replace_collision_spheres(self.spheres)
            self.gpu_ik.replace_collision_primitives(self.primitives)

    def sync_collision_model(self):
        """Keep CPU acceptance and GPU optimization on identical geometry."""
        with jax.default_device(self.gpu):
            if self.spheres != self.ik.collision_spheres:
                self.spheres = self.ik.collision_spheres
                self.gpu_ik.replace_collision_spheres(self.spheres)
            if self.primitives != self.ik.collision_primitives:
                self.primitives = self.ik.collision_primitives
                self.gpu_ik.replace_collision_primitives(self.primitives)

    def warmup(self):
        # Compilation is startup work, not a requested motion's deadline.
        self.sync_collision_model()
        with jax.default_device(self.gpu):
            q = self.gpu_ik.default_configuration()
            h = self.gpu_ik.forward(q)
            targets = self.gpu_ik.elbow_outward_coordinates(q) + self.offsets[:, None]
            solve_elbow_batch(self.gpu_ik, [q]*len(self.offsets), h, targets)

    def solve(self, facing, *, approach_ratio, minimum_gap_m=0.1, start_configuration=None):
        with jax.default_device(self.cpu):
            return self._solve(facing, approach_ratio, minimum_gap_m,
                               facing.configuration if start_configuration is None else start_configuration)

    def _solve(self, facing, ratio, minimum_gap, start):
        begin = time.perf_counter()

        def check_deadline():
            if time.perf_counter()-begin > self.deadline_s:
                raise TimeoutError("hybrid_approach_deadline_exceeded")

        direct = solve_collision_aware_palm_approach(
            self.ik, facing, approach_ratio=ratio, minimum_gap_m=minimum_gap,
            start_configuration=start, elbow_outward_offsets_m=())
        check_deadline()
        if direct.success:
            return direct
        detour_begin = time.perf_counter()
        hands = self.ik.forward(start)
        targets = self.ik.elbow_outward_coordinates(start) + self.offsets[:, None]
        with jax.default_device(self.gpu):
            self.sync_collision_model()
            waypoints = solve_elbow_batch(self.gpu_ik, [start]*len(self.offsets), hands, targets)
            check_deadline()
            finals = solve_elbow_batch(self.gpu_ik, waypoints,
                                       direct.approach_solution.target_hands, targets)
        gpu_s = time.perf_counter()-detour_begin
        check_deadline()
        candidates = []
        validation_begin = time.perf_counter()
        path_checks = 0
        # Rank using the same objective before expensive validation. The first
        # valid route is still the minimum-motion valid candidate, not merely
        # the first GPU result. Invalid candidates never skip the CPU gates.
        ranked = sorted(zip(self.offsets, waypoints, finals),
                        key=lambda item: (_arm_motion(start, item[1], item[2]), item[0]))
        for offset, waypoint, final in ranked:
            check_deadline()
            try:
                w = validate_candidate(self.ik, start, waypoint.q_sdk, hands)
                f = validate_candidate(self.ik, start, final.q_sdk,
                                       direct.approach_solution.target_hands)
            except ValueError:
                continue
            if not w.success or not f.success:
                continue
            first = self.ik.check_self_collision_path(start, w.configuration)
            second = self.ik.check_self_collision_path(w.configuration, f.configuration)
            path_checks += 2
            if not first.collision_free or not second.collision_free:
                continue
            solved = self.ik.forward(f.configuration)
            approach = replace(direct.approach_solution, ik_result=f,
                               solved_hands=solved, actual_gap_m=palm_gap_m(solved))
            candidates.append(PalmApproachRoute(
                approach, "detour", w.configuration, float(offset),
                min(first.min_collision_distance_m, second.min_collision_distance_m),
                _arm_motion(start, w.configuration, f.configuration), f.configuration))
            break
        check_deadline()
        route = min(candidates, key=lambda r: (r.total_arm_motion_rad, r.elbow_outward_offset_m)) if candidates else direct
        end = time.perf_counter()
        return replace(route, timing=ApproachPlanningTiming(
            total_s=end-begin, ik_s=direct.timing.ik_s+gpu_s,
            collision_s=direct.timing.collision_s+end-validation_begin,
            detour_s=end-detour_begin, ik_calls=1+2*len(self.offsets),
            path_checks=1+path_checks))
