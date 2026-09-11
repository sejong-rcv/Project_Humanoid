"""Offline scalar-vs-batched comparison; no DDS, simulator, or actuation.

Run with PYTHONPATH=src python experiments/benchmark_approach_planning.py.
The scalar implementation is the pre-batching path checker, retained here
only as a reproducible benchmark oracle. Cold compilation is reported apart.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import time
from types import MethodType

import jax
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.solver import BimanualIK, CollisionPathCheck
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK
from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
from igris_pyroki.palm_approach import solve_collision_aware_palm_approach


def scalar_path(self, start, end, *, max_joint_step_rad=math.radians(0.5), clearance_m=None):
    start = start if isinstance(start, RobotConfiguration) else RobotConfiguration(start)
    end = end if isinstance(end, RobotConfiguration) else RobotConfiguration(end)
    clearance = self.config.collision_margin_m if clearance_m is None else clearance_m
    delta = end.q_sdk - start.q_sdk
    count = max(1, int(math.ceil(np.max(np.abs(delta))/max_joint_step_rad)))
    last_safe, minimum = start, math.inf
    for i in range(count+1):
        q = RobotConfiguration(start.q_sdk + i/count * delta)
        minimum = min(minimum, self.minimum_self_collision_distance(q))
        if minimum < clearance:
            return CollisionPathCheck(False, minimum, i+1, i/count, last_safe)
        last_safe = q
    return CollisionPathCheck(True, minimum, count+1, None, last_safe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('artifacts/mujoco_palm_campaign_2026-09-08/mujoco-elbow-75-approach80-plan.json'))
    parser.add_argument('--collision', type=Path, default=Path('igris_collision_spheres.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--ratios', type=float, nargs='+', default=[0.05, 0.10, 0.15, 0.20])
    args = parser.parse_args()
    data = json.loads(args.source.read_text())
    measured = RobotConfiguration(data.get('return_q_sdk', data.get('captured_q')))
    imu = data.get('imu_wxyz') or [1, 0, 0, 0]
    ik, ground, wrist = BimanualIK(), WristAxisAlignmentIK(), WristOrientationIK()
    spheres = CollisionEnvelope.load_json(args.collision).to_pyroki()
    for solver in (ik, ground, wrist):
        solver.replace_collision_spheres(spheres)
    facing = solve_ground_aligned_facing_palms(
        ground, wrist, measured, imu, elbow_pitch_rad=np.radians([-95, -82]))
    assert facing.success, facing.reasons
    q = facing.configuration
    end = q.q_sdk.copy()
    end[18] += math.radians(10)
    batch = ik.check_self_collision_path
    scalar = MethodType(scalar_path, ik)
    begin = time.perf_counter()
    batch(q, end)
    cold_s = time.perf_counter()-begin
    hands = ik.forward(q)
    ik.solve(q, hands.left, hands.right)

    def run(method):
        ik.check_self_collision_path = method
        start = q
        routes = []
        begin = time.perf_counter()
        for ratio in args.ratios:
            route = solve_collision_aware_palm_approach(
                ik, facing, approach_ratio=ratio, start_configuration=start)
            routes.append(route)
            if not route.success:
                break
            start = route.configuration
        return time.perf_counter()-begin, routes

    # Exclude optimization and route-shape first-use compilation from warm trials.
    run(scalar)
    run(batch)
    results = []
    for repeat in range(args.repeats):
        pair = {}
        for name, method in ((('scalar', scalar), ('batch', batch)) if repeat%2 == 0
                             else (('batch', batch), ('scalar', scalar))):
            elapsed, routes = run(method)
            pair[name] = (elapsed, routes)
            results.append(dict(repeat=repeat, mode=name, elapsed_s=elapsed,
                                routes=[dict(mode=r.mode, success=r.success,
                                             ratio=r.approach_solution.approach_ratio,
                                             clearance_m=r.min_collision_distance_m,
                                             q_sdk=r.configuration.q_sdk.tolist(),
                                             timing=asdict(r.timing)) for r in routes]))
        old, new = pair['scalar'][1], pair['batch'][1]
        assert len(old) == len(new)
        for a, b in zip(old, new):
            assert (a.mode, a.success) == (b.mode, b.success)
            np.testing.assert_allclose(a.configuration.q_sdk, b.configuration.q_sdk, atol=1e-6, rtol=0)
            assert abs(a.min_collision_distance_m-b.min_collision_distance_m) < 2e-7
    payload = dict(source=str(args.source.resolve()), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                   collision_spheres=spheres, measured_q_sdk=measured.q_sdk.tolist(), imu_wxyz=imu,
                   elbow_seed_deg=[-95, -82], python=platform.python_version(),
                   jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                   first_batch_path_including_compile_s=cold_s, equivalent=True,
                   hardware_commands=False, trials=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+'\n')
    for mode in ('scalar', 'batch'):
        trials = [t for t in results if t['mode'] == mode]
        print(mode, 'median_s=', np.median([t['elapsed_s'] for t in trials]),
              'median_ik_s=', np.median([sum(r['timing']['ik_s'] for r in t['routes']) for t in trials]),
              'median_collision_s=', np.median([sum(r['timing']['collision_s'] for r in t['routes']) for t in trials]), flush=True)
    print('equivalent=True; output=', args.output, flush=True)


if __name__ == '__main__':
    main()
