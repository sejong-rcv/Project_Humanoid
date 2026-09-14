"""Offline hybrid integration benchmark; includes CPU result/path validation."""
import json
import argparse
from dataclasses import asdict
from pathlib import Path
import time

import jax
import numpy as np

from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.hybrid_approach import HybridPalmApproach
from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
from igris_pyroki.solver import BimanualIK
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--counts', nargs='+', type=int, default=[8, 16, 32])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', jax.devices('cpu')[0])
    source = Path('artifacts/mujoco_palm_campaign_2026-09-08/mujoco-elbow-75-approach80-plan.json')
    q = RobotConfiguration(json.loads(source.read_text())['captured_q'])
    spheres = CollisionEnvelope.load_json('igris_collision_spheres.json').to_pyroki()
    ground, wrist, ik = WristAxisAlignmentIK(), WristOrientationIK(), BimanualIK()
    for solver in (ground, wrist, ik):
        solver.replace_collision_spheres(spheres)
    facing = solve_ground_aligned_facing_palms(ground, wrist, q, [1, 0, 0, 0],
                                              elbow_pitch_rad=np.radians([-95, -82]))
    assert facing.success
    ik.warmup(facing.configuration)
    rows = []
    for count in args.counts:
        planner = HybridPalmApproach(ik, candidate_count=count, deadline_s=10, device=gpu)
        planner.warmup()
        # Compile outside warm measurements; result correctness still checked.
        for iteration in range(-1, args.repeats):
            started = time.perf_counter()
            route = planner.solve(facing, approach_ratio=0.97)
            elapsed = time.perf_counter()-started
            assert route.success, route.mode
            assert route.min_collision_distance_m >= ik.config.collision_margin_m
            row = dict(count=count, iteration=iteration, elapsed_s=elapsed,
                       mode=route.mode, offset_m=route.elbow_outward_offset_m,
                       motion_rad=route.total_arm_motion_rad,
                       clearance_m=route.min_collision_distance_m,
                       timing=asdict(route.timing),
                       q_sdk=route.configuration.q_sdk.tolist())
            rows.append(row)
            print({k:v for k,v in row.items() if k!='q_sdk'}, flush=True)
        # A clear direct route must not enter the GPU candidate solver.
        def unexpected_gpu(*args, **kwargs):
            raise AssertionError('direct path entered GPU')
        import igris_pyroki.hybrid_approach as module
        original = module.solve_elbow_batch
        module.solve_elbow_batch = unexpected_gpu
        try:
            assert planner.solve(facing, approach_ratio=0.05).mode == 'direct'
        finally:
            module.solve_elbow_batch = original
        planner.deadline_s = 1e-9
        try:
            planner.solve(facing, approach_ratio=0.05)
        except TimeoutError:
            pass
        else:
            raise AssertionError('expired plan was accepted')
    path = Path('artifacts/gpu_planning_2026-09-09/hybrid_counts.json')
    path.write_text(json.dumps(dict(device=str(gpu), hardware_commands=False,
                                   source=str(source), anchor_q_sdk=facing.configuration.q_sdk.tolist(),
                                   collision_spheres=spheres, results=rows), indent=2)+'\n')
    print('hybrid validation PASS', path, flush=True)


if __name__ == '__main__':
    main()
