"""Build separate mesh-cover candidates; never edits the user's collision JSON."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import trimesh

from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.collision_mesh_fit import (
    REFIT_LINKS, load_link_mesh, mesh_surface_points, refit_upper_body, sphere_clearances,
)
from igris_pyroki.solver import COLLISION_SPHERES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/collision_refit_2026-09-10'))
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = Path('igris_collision_spheres.json')
    before_hash = hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None
    meshes = {name: load_link_mesh(name) for name in REFIT_LINKS}
    samples = {name: mesh_surface_points(mesh) for name, mesh in meshes.items()}
    models = {'baseline': COLLISION_SPHERES,
        'compact': refit_upper_body(COLLISION_SPHERES, torso_grid=(2, 2, 3), arm_grid=(1, 1, 4)),
        'balanced': refit_upper_body(COLLISION_SPHERES, torso_grid=(3, 3, 5), arm_grid=(2, 2, 3)),
        'side_focused': refit_upper_body(COLLISION_SPHERES, torso_grid=(4, 2, 8), arm_grid=(2, 2, 5))}
    report = dict(hardware_commands=False, user_json_sha256=before_hash,
                  method='convex-hull grid cells enclosed by spheres; concavities filled', models={})
    unit = trimesh.creation.icosphere(subdivisions=2).vertices
    for label, model in models.items():
        CollisionEnvelope.from_pyroki(model).save_json(args.output_dir/f'{label}.json')
        metrics = {}
        for name in REFIT_LINKS:
            clearance = sphere_clearances(samples[name], model[name])
            sphere_points = np.concatenate([np.asarray(c)+r*unit for c,r in zip(model[name]['centers'], model[name]['radii'])])
            signed = trimesh.proximity.signed_distance(meshes[name], sphere_points)
            metrics[name] = dict(spheres=len(model[name]['radii']), sample_count=len(clearance),
                uncovered_samples=int((clearance > 1e-8).sum()),
                max_sample_undercoverage_m=float(max(0, clearance.max())),
                max_sample_overreach_m=float(max(0, -signed.min())),
                mesh_watertight=bool(meshes[name].is_watertight))
        report['models'][label] = dict(spheres=sum(len(s['radii']) for s in model.values()), coverage=metrics)
        print(label, report['models'][label], flush=True)
    if args.benchmark:
        benchmark(models, report)
    assert not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest() == before_hash
    output = args.output_dir/'report.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    print('PASS: user JSON unchanged;', output, flush=True)


def benchmark(models, report):
    import jax
    from igris_pyroki.configuration import RobotConfiguration
    from igris_pyroki.hybrid_approach import HybridPalmApproach, validate_candidate
    from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
    from igris_pyroki.palm_twist import solve_parallel_palm_twist
    from igris_pyroki.solver import BimanualIK
    from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK
    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', jax.devices('cpu')[0])
    folder = Path('artifacts/shoulder_probe_2026-09-10')
    source = json.loads((folder/'lowstate.json').read_text())
    old = json.loads((folder/'iterations.json').read_text())
    final = json.loads((folder/'deadline16.json').read_text())['rows'][-1]['q_sdk']
    ground, wrist = WristAxisAlignmentIK(), WristOrientationIK()
    facing = solve_ground_aligned_facing_palms(ground, wrist, RobotConfiguration(source['captured_q']),
                    source['imu_wxyz'], elbow_pitch_rad=np.radians(old['elbows_deg']))
    assert facing.success
    start = RobotConfiguration(old['start_q'])
    old_waypoint = old['ablation'][0]['candidates'][0]['waypoint_q']
    poses = {'measured': source['captured_q'], 'facing': old['facing_q'],
             'old_approach_start': old['start_q'], 'old_waypoint': old_waypoint, 'old_approach_final': final}
    report['replay_source'] = str(folder/'lowstate.json')
    report['poses'] = poses
    report['source_imu_wxyz'] = source['imu_wxyz']
    for label, model in models.items():
        ik = BimanualIK()
        ik.replace_collision_spheres(model)
        ik.warmup(start)
        item = report['models'][label]
        item['active_pairs'] = len(ik.collision.active_idx_i)
        item['pose_clearance_m'] = {name: ik.minimum_self_collision_distance(RobotConfiguration(q)) for name,q in poses.items()}
        item['old_route_paths'] = []
        for a,b in ((start, RobotConfiguration(old_waypoint)), (RobotConfiguration(old_waypoint), RobotConfiguration(final))):
            path = ik.check_self_collision_path(a,b)
            item['old_route_paths'].append(dict(free=path.collision_free, clearance_m=path.min_collision_distance_m))
        planner = HybridPalmApproach(ik, candidate_count=16, max_iterations=16, deadline_s=30, device=gpu)
        planner.warmup()
        item['planning'] = []
        for repeat in (-1, 0, 1):
            ik.reset(start)
            begin = time.perf_counter()
            route = planner.solve(facing, approach_ratio=old['failed_ratio'], start_configuration=start)
            elapsed = time.perf_counter()-begin
            item['planning'].append(dict(repeat=repeat, wall_s=elapsed, success=route.success,
                mode=route.mode, clearance_m=route.min_collision_distance_m, timing=asdict(route.timing)))
        # Re-evaluate twist from the same previously accepted approach endpoint.
        if label == 'baseline':
            approach_template = route.approach_solution
        final_q = RobotConfiguration(final)
        hands = ik.forward(final_q)
        result = validate_candidate(ik, final_q, final_q.q_sdk, hands)
        approach = replace(approach_template, ik_result=result, solved_hands=hands)
        twist = solve_parallel_palm_twist(ik, approach, twist_angle_rad=np.radians(9))
        path = ik.check_self_collision_path(final_q, twist.configuration)
        item['twist_9deg'] = dict(success=twist.success and path.collision_free,
            pose_success=twist.success, reasons=list(twist.reasons),
            path_free=path.collision_free, clearance_m=path.min_collision_distance_m)
        print('BENCHMARK', label, item, flush=True)


if __name__ == '__main__':
    main()
