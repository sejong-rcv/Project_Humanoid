"""Offline CPU/GPU detour experiment, deliberately not wired to live GUI."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.geometry import HandPoses
from igris_pyroki.solver import BimanualIK, _solve_elbow_outward_jax
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK
from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
from igris_pyroki.palm_approach import (
    DEFAULT_ELBOW_OUTWARD_OFFSETS_M, PalmApproachRoute, PalmApproachSolution,
    _arm_motion, palm_gap_m, solve_minimum_motion_palm_approach,
    solve_collision_aware_palm_approach,
)


@jdc.jit
def _batch_elbows(robot, collision, wxyz, xyz, links, elbows, outward, rests, weights, config):
    return jax.vmap(lambda target, rest: _solve_elbow_outward_jax(
        robot, collision, wxyz, xyz, links, elbows, target, rest, weights, config,
    ))(outward, rests)


def solve_elbow_batch(ik, starts, hands, targets):
    """Independent reset-to-start solves; preserve the caller's warm state."""
    seeds = np.stack([ik.to_pyroki(start) for start in starts])
    started = time.perf_counter()
    solved = np.array(_batch_elbows(
        ik.robot, ik.collision,
        jnp.asarray(np.stack([hands.left.wxyz, hands.right.wxyz])),
        jnp.asarray(np.stack([hands.left.position, hands.right.position])),
        jnp.asarray(ik._target_indices), jnp.asarray(ik._elbow_link_indices),
        jnp.asarray(targets), jnp.asarray(seeds),
        jnp.asarray(ik._rest_weights), ik.config,
    ), dtype=np.float64, copy=True)  # Synchronize before timing/postprocessing.
    saved = ik._last_q.copy()
    try:
        return [ik._build_result(configuration=start, q_seed=seed, q_solved=row,
                                 left=hands.left, right=hands.right, started=started)
                for start, seed, row in zip(starts, seeds, solved)]
    finally:
        ik._last_q = saved


def solve_batched_route(ik, facing, ratio, start):
    """Batch the eight alternatives, not the dependent approach segments."""
    direct = solve_minimum_motion_palm_approach(
        ik, facing, approach_ratio=ratio, start_configuration=start)
    direct_path = ik.check_self_collision_path(start, direct.configuration)
    if direct.success and direct_path.collision_free:
        return PalmApproachRoute(direct, "direct", None, 0,
                                 direct_path.min_collision_distance_m,
                                 _arm_motion(start, start, direct.configuration), direct.configuration)
    offsets = np.asarray(DEFAULT_ELBOW_OUTWARD_OFFSETS_M)
    targets = ik.elbow_outward_coordinates(start) + offsets[:, None]
    waypoints = solve_elbow_batch(ik, [start]*len(offsets), ik.forward(start), targets)
    first_paths = [ik.check_self_collision_path(start, w.configuration) if w.success else None
                   for w in waypoints]
    # Keep the batch shape fixed; invalid lanes are never eligible for selection.
    finals = solve_elbow_batch(ik, [w.configuration for w in waypoints], direct.target_hands, targets)
    candidates = []
    for offset, waypoint, first, final in zip(offsets, waypoints, first_paths, finals):
        if first is None or not first.collision_free or not final.success:
            continue
        second = ik.check_self_collision_path(waypoint.configuration, final.configuration)
        if not second.collision_free:
            continue
        hands = ik.forward(final.configuration)
        approach = PalmApproachSolution(facing, ratio, direct.initial_gap_m, direct.target_gap_m,
                                        direct.target_hands, final, hands, palm_gap_m(hands))
        candidates.append(PalmApproachRoute(
            approach, "detour", waypoint.configuration, float(offset),
            min(first.min_collision_distance_m, second.min_collision_distance_m),
            _arm_motion(start, waypoint.configuration, final.configuration), final.configuration))
    if candidates:
        return min(candidates, key=lambda r: (r.total_arm_motion_rad, r.elbow_outward_offset_m))
    return PalmApproachRoute(direct, "blocked", None, 0, direct_path.min_collision_distance_m,
                             _arm_motion(start, start, direct.configuration), direct_path.last_safe_configuration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--expect-backend', choices=['cpu', 'gpu'], required=True)
    args = parser.parse_args()
    assert jax.default_backend() == args.expect_backend, jax.devices()
    source = Path('artifacts/mujoco_palm_campaign_2026-09-08/mujoco-elbow-75-approach80-plan.json')
    measured = RobotConfiguration(json.loads(source.read_text())['captured_q'])
    spheres = CollisionEnvelope.load_json('igris_collision_spheres.json').to_pyroki()
    # Identical CPU-generated anchor for both backends; only the planner changes.
    with jax.default_device(jax.devices('cpu')[0]):
        ground, wrist = WristAxisAlignmentIK(), WristOrientationIK()
        for solver in (ground, wrist):
            solver.replace_collision_spheres(spheres)
        facing = solve_ground_aligned_facing_palms(
            ground, wrist, measured, [1, 0, 0, 0], elbow_pitch_rad=np.radians([-95, -82]))
    assert facing.success, facing.reasons
    ik = BimanualIK()
    ik.replace_collision_spheres(spheres)
    trials, cold = [], []
    for case, ratios in [('direct20', [0.05, 0.10, 0.15, 0.20]), ('detour97', [0.97])]:
        for iteration in range(-1, args.repeats):
            modes = ['sequential', 'batched'] if iteration % 2 else ['batched', 'sequential']
            for mode in modes:
                start, routes = facing.configuration, []
                begin = time.perf_counter()
                for ratio in ratios:
                    route = (solve_collision_aware_palm_approach(ik, facing, approach_ratio=ratio,
                                                               start_configuration=start)
                             if mode == 'sequential' else solve_batched_route(ik, facing, ratio, start))
                    routes.append(dict(success=route.success, mode=route.mode, offset=route.elbow_outward_offset_m,
                                       clearance_m=route.min_collision_distance_m,
                                       q_sdk=route.configuration.q_sdk.tolist(),
                                       diagnostics=asdict(route.approach_solution.result.diagnostics)))
                    if not route.success:
                        break
                    start = route.configuration
                row = dict(case=case, mode=mode, iteration=iteration,
                           elapsed_s=time.perf_counter()-begin, routes=routes)
                (cold if iteration < 0 else trials).append(row)
                print(json.dumps({k: v for k, v in row.items() if k != 'routes'}), flush=True)
    payload = dict(backend=jax.default_backend(), devices=[str(d) for d in jax.devices()], jax=jax.__version__,
                   numpy=np.__version__, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   anchor_q_sdk=facing.configuration.q_sdk.tolist(), collision_spheres=spheres,
                   hardware_commands=False, cold=cold, trials=trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+'\n')
    print('saved', args.output, flush=True)


if __name__ == '__main__':
    main()
