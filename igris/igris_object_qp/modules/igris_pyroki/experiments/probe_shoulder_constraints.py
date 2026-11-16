"""Read-only capture followed by matched offline elbow-cost ablation.

Never constructs a command streamer. GUI and robot settings are not changed.
"""
import argparse
from dataclasses import asdict, replace
import json
import math
from itertools import product
from pathlib import Path
import time

import numpy as np


def capture(path):
    from igris_pyroki.robot.sdk_transport import IgrisSdkTransport
    from igris_pyroki.robot.state_monitor import ReadOnlyRobotStateMonitor
    monitor = ReadOnlyRobotStateMonitor(IgrisSdkTransport(0, 'igris_c_IG17',
        imu_mount_wxyz=[math.sqrt(.5), 0, math.sqrt(.5), 0]))
    try:
        monitor.start()
        until = time.monotonic()+5
        while time.monotonic() < until:
            state = monitor.latest_lowstate()
            if state is not None and state.imu_wxyz is not None and time.monotonic()-state.received_at_s < .1:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(captured_q=state.q_joint.tolist(),
                    imu_wxyz=state.imu_wxyz.tolist(), received_at_s=state.received_at_s,
                    source='single live LowState; not the existing GUI frozen anchor',
                    hardware_commands=False), indent=2)+'\n')
                print('read-only capture saved:', path, flush=True)
                return
            time.sleep(.02)
        raise TimeoutError('no fresh LowState with IMU within 5 s')
    finally:
        monitor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--elbows', type=float, nargs=2, default=[-100, -96])
    parser.add_argument('--iterations', type=int, nargs='+', default=[100])
    parser.add_argument('--weights', type=float, nargs='+', default=[10.0, 0.0])
    args = parser.parse_args()
    if args.capture_only:
        capture(args.source)
        return
    import jax
    import jax.numpy as jnp
    from igris_pyroki.configuration import RobotConfiguration
    from igris_pyroki.constants import URDF_JOINT_NAMES
    from igris_pyroki.hybrid_approach import HybridPalmApproach, solve_elbow_batch, validate_candidate
    from igris_pyroki.palm_approach import solve_collision_aware_palm_approach
    from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
    from igris_pyroki.solver import BimanualIK
    from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK

    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', jax.devices('cpu')[0])
    data = json.loads(args.source.read_text())
    measured = RobotConfiguration(data['captured_q'])
    ground, wrist, ik = WristAxisAlignmentIK(), WristOrientationIK(), BimanualIK()
    facing = solve_ground_aligned_facing_palms(ground, wrist, measured,
        data['imu_wxyz'], elbow_pitch_rad=np.radians(args.elbows))
    assert facing.success, facing.reasons
    ik.warmup(facing.configuration)
    lower, upper = ik.sdk_limits
    shoulder_ids = [i for i,n in enumerate(URDF_JOINT_NAMES) if 'shoulder' in n]
    geom_to_link = np.asarray(ik.collision._geom_to_link_idx)

    def diagnostics(q):
        distances = np.asarray(ik.collision.compute_self_collision_distance(ik.robot, jnp.asarray(ik.to_pyroki(q))))
        closest = int(np.argmin(distances))
        pair = [ik.collision.link_names[int(geom_to_link[index])]
                for index in (ik.collision.active_idx_i[closest], ik.collision.active_idx_j[closest])]
        return dict(shoulders={URDF_JOINT_NAMES[i]: dict(q_deg=float(np.degrees(q.q_sdk[i])),
            lower_deg=float(np.degrees(lower[i])), upper_deg=float(np.degrees(upper[i])),
            margin_deg=float(np.degrees(min(q.q_sdk[i]-lower[i], upper[i]-q.q_sdk[i]))))
            for i in shoulder_ids}, min_clearance_m=float(distances[closest]), pair=pair)

    start = facing.configuration
    progress = []
    for ratio in np.arange(.05, 1.001, .05):
        route = solve_collision_aware_palm_approach(ik, facing, approach_ratio=float(ratio),
            start_configuration=start, elbow_outward_offsets_m=())
        progress.append(dict(ratio=float(ratio), success=route.success,
                             reasons=route.approach_solution.ik_result.reasons))
        if not route.success:
            break
        start = route.configuration
    else:
        raise RuntimeError('all direct segments succeeded; failure not reproduced')
    hands = ik.forward(start)
    desired = route.approach_solution.target_hands
    path = ik.check_self_collision_path(start, route.configuration)
    count = max(1, int(math.ceil(np.max(np.abs(route.configuration.q_sdk-start.q_sdk))/math.radians(.5))))
    fraction = path.first_blocked_fraction
    blocked_q = RobotConfiguration(start.q_sdk + (fraction or 0)*(route.configuration.q_sdk-start.q_sdk))
    report = dict(source=str(args.source), source_kind=data.get('source'), hardware_commands=False,
        candidates=16, collision_spheres=ik.collision_spheres, config=asdict(ik.config),
        elbows_deg=args.elbows, progress=progress, failed_ratio=float(ratio),
        facing_q=facing.configuration.q_sdk.tolist(), start_q=start.q_sdk.tolist(),
        start=diagnostics(start), direct=diagnostics(route.configuration),
        direct_reasons=route.approach_solution.ik_result.reasons,
        direct_path=dict(collision_free=path.collision_free, first_blocked_fraction=fraction,
            samples=count+1, first_blocked=diagnostics(blocked_q)), ablation=[])
    print('first failure', ratio, report['direct_reasons'], report['direct_path'], flush=True)
    # Hold both 6D hand targets, all joint limits, and collision costs unchanged.
    # A 0 elbow cost deliberately removes only the extra outward objective.
    for weight, budget in product(args.weights, args.iterations):
        planner = HybridPalmApproach(BimanualIK(replace(ik.config, elbow_outward_weight=weight,
                                     elbow_max_iterations=budget)),
                                     candidate_count=16, deadline_s=30, max_iterations=budget, device=gpu)
        planner.warmup()
        targets = ik.elbow_outward_coordinates(start) + planner.offsets[:, None]
        trials = []
        for iteration in (-1, 0, 1):
            with jax.default_device(gpu):
                begin = time.perf_counter()
                waypoints = solve_elbow_batch(planner.gpu_ik, [start]*16, hands, targets)
                middle = time.perf_counter()
                finals = solve_elbow_batch(planner.gpu_ik, waypoints, desired, targets)
                end = time.perf_counter()
            trials.append(dict(iteration=iteration, waypoint_s=middle-begin, final_s=end-middle, gpu_s=end-begin))
        candidates = []
        for offset, waypoint, final in zip(planner.offsets, waypoints, finals):
            try:
                w = validate_candidate(ik, start, waypoint.q_sdk, hands)
                f = validate_candidate(ik, start, final.q_sdk, desired)
                a = ik.check_self_collision_path(start, waypoint)
                b = ik.check_self_collision_path(waypoint, final)
                candidates.append(dict(offset_m=float(offset), success=w.success and f.success and a.collision_free and b.collision_free,
                    waypoint_reasons=w.reasons, final_reasons=f.reasons,
                    first_path_free=a.collision_free, second_path_free=b.collision_free,
                    path_clearance_m=min(a.min_collision_distance_m, b.min_collision_distance_m),
                    waypoint=diagnostics(waypoint), final=diagnostics(final),
                    waypoint_q=waypoint.q_sdk.tolist(), final_q=final.q_sdk.tolist()))
            except ValueError as exc:
                candidates.append(dict(offset_m=float(offset), success=False, error=str(exc)))
        report['ablation'].append(dict(elbow_weight=weight, max_iterations=budget, trials=trials, candidates=candidates))
        print('elbow_weight', weight, 'iterations', budget, 'valid', sum(c['success'] for c in candidates), 'timings', trials, flush=True)
    assert args.output is not None, '--output is required for replay'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print('probe completed:', args.output, flush=True)


if __name__ == '__main__':
    main()
