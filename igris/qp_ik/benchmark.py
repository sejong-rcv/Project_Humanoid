"""Deterministic QP comparisons with all requested cases retained in evidence."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import sys

import mujoco
import numpy as np
import proxsuite
from scipy.spatial.transform import Rotation

from igris.hl_ik.common import ROOT, SDK_NAMES, OUTPUT, save_json, sha256
from igris.hl_ik.geometry import SphereGeometry
from .solver import TorsoQPIK


def seed_pose():
    q = np.zeros(31)
    q[15:29] = [-.4, .5, .1, -1.2, .1, .1, .1,
                -.4, -.5, -.1, -1.2, -.1, -.1, .1]
    return q


def percentiles(values):
    return dict(zip(['p50', 'p95', 'p99', 'max'], map(float, np.percentile(values, [50, 95, 99, 100]))))


def summarize(records, qs, dt, audit_hits):
    velocity = np.diff(qs[:, 15:29], axis=0)/dt
    acceleration = np.diff(velocity, axis=0)/dt
    return dict(frames=len(records), accepted=sum(r.accepted for r in records),
                converged=sum(r.converged for r in records), reasons=dict(Counter(r.reason for r in records)),
                position_mm=percentiles([r.position_error_m*1000 for r in records]),
                orientation_deg=percentiles([np.rad2deg(r.orientation_error_rad) for r in records]),
                total_step_ms=percentiles([r.elapsed_ms for r in records]),
                qp_ms=percentiles([r.qp_ms for r in records]),
                qp_cold_restarts=sum(r.qp_restarts for r in records),
                minimum_proxy_distance_mm=min(r.min_distance_m for r in records)*1000,
                max_joint_velocity_rad_s=float(np.abs(velocity).max()),
                max_joint_acceleration_rad_s2=float(np.abs(acceleration).max()),
                detailed_sphere_collision_frames=len(audit_hits),
                detailed_collision_pairs=dict(Counter('/'.join(h['pair']) for h in audit_hits)))


def run_stream(solver, goals, reference, dt, output, *, audit, feedforward=False, initial_goal=None):
    q = reference[0].copy()
    anchor = q[15:29].copy()
    previous_velocity = np.zeros(14)
    records, qs, hits = [], [], []
    full = SphereGeometry(solver.model) if audit else None
    previous_goal = goals[0] if initial_goal is None else initial_goal
    for i, target in enumerate(goals):
        q[:15] = reference[i, :15]
        twist = np.zeros((2, 6))
        if feedforward:
            twist[:, :3] = (target[:, :3]-previous_goal[:, :3])/dt
            twist[:, 3:] = (Rotation.from_quat(target[:, 3:], scalar_first=True)
                            * Rotation.from_quat(previous_goal[:, 3:], scalar_first=True).inv()).as_rotvec()/dt
        previous_goal = target.copy()
        r = solver.step(target, q, dt=dt, posture=anchor, previous_velocity=previous_velocity, target_twist=twist,
                        position_tolerance=.005, orientation_tolerance=np.deg2rad(2))
        previous_velocity = (r.q[15:29]-q[15:29])/dt
        q = r.q.copy()
        records.append(r)
        qs.append(q)
        if full:
            hit = full.collision(solver.data)
            if hit:
                hits.append(dict(frame=i, **hit))
    qs = np.array(qs)
    np.savez_compressed(output, q=qs, goals=goals, reference=reference,
                        dt=dt, sdk_names=SDK_NAMES,
                        position_error_m=[r.position_error_m for r in records],
                        orientation_error_rad=[r.orientation_error_rad for r in records],
                        distance_m=[r.min_distance_m for r in records],
                        elapsed_ms=[r.elapsed_ms for r in records],
                        qp_ms=[r.qp_ms for r in records],
                        accepted=[r.accepted for r in records], reasons=[r.reason for r in records])
    summary = summarize(records, qs, dt, hits)
    summary['feedforward'] = 'current minus previous target; no future targets' if feedforward else 'none'
    summary['detailed_collision_audit'] = 'all output frames; configured spheres, no corridor audit' if full else 'not performed'
    save_json(output.with_suffix('.json'), dict(**summary, detailed_hits=hits))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recorded', action='store_true', help='also evaluate every existing held-out fixture')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    q0 = seed_pose()
    generator = TorsoQPIK()
    initial_goals, _ = generator.kinematics(q0)
    rng = np.random.default_rng(20260915)
    static_targets = []
    for amplitude in [.12, .45]:
        for _ in range(24):
            q = q0.copy()
            q[15:29] += rng.uniform(-amplitude, amplitude, 14)
            goal, _ = generator.kinematics(q)
            legal = (np.all(q[15:29] >= generator.limits[:, 0])
                     and np.all(q[15:29] <= generator.limits[:, 1])
                     and np.all(generator.A@q[15:29] <= generator.b))
            static_targets.append((goal, bool(legal and generator.geometry.distances(generator.data).min() >= generator.clearance), amplitude))
    ts = np.arange(1200)*.01
    reference = np.tile(q0, (len(ts), 1))
    amps = np.tile([.15, .08, .10, .14, .12, .06, .04], 2)
    phase = np.tile(np.arange(7)*.35, 2)
    reference[:, 15:29] += amps*(np.sin(2*np.pi*.15*ts[:, None]+phase)-np.sin(phase))
    # Prescribed waist motion must not alter torso-relative arm targets.
    reference[:, 0] = .25*np.sin(ts)
    goals = np.array([generator.kinematics(q)[0] for q in reference])
    rows = {}
    for mode in ['weighted', 'hierarchical']:
        solver = TorsoQPIK(mode=mode)
        static_rows = []
        for i, (goal, reference_legal, amplitude) in enumerate(static_targets):
            r = solver.solve(goal, q0)
            static_rows.append(dict(case=i, target_reference_legal=reference_legal, amplitude_rad=amplitude,
                                    **{k:v for k,v in asdict(r).items() if k != 'q'}, q=r.q.tolist()))
        save_json(out/f'static_{mode}.json', static_rows)
        static_summary = dict(cases=len(static_rows), converged=sum(r['converged'] for r in static_rows),
                              legal_reference_targets=sum(r['target_reference_legal'] for r in static_rows),
                              converged_legal_reference=sum(r['converged'] and r['target_reference_legal'] for r in static_rows),
                              qp_cold_restarts=sum(r['qp_restarts'] for r in static_rows),
                              solve_ms=percentiles([r['elapsed_ms'] for r in static_rows]),
                              iterations=percentiles([r['iterations'] for r in static_rows]))
        # Warmup is explicitly separate from the 1200 measured output ticks.
        for _ in range(10):
            solver.step(initial_goals, q0)
        stream = run_stream(solver, goals, reference, .01, out/f'stream_{mode}.npz', audit=True, feedforward=True)
        rows[mode] = dict(static=static_summary, stream=stream)
        print(mode, json.dumps(rows[mode]), flush=True)
    stress = {}
    for case in ['torso', 'cross']:
        target = initial_goals.copy()
        if case == 'torso':
            target[0, :3] = [0, 0, .1]
        else:
            target[0, :3], target[1, :3] = initial_goals[1, :3], initial_goals[0, :3]
        for collision in [True, False]:
            key = f'{case}_{"guarded" if collision else "unguarded"}'
            solver = TorsoQPIK(collision=collision)
            stress[key] = run_stream(solver, np.tile(target, (400, 1, 1)), np.tile(q0, (400, 1)),
                                     .01, out/f'{key}.npz', audit=True)
            print(key, json.dumps(stress[key]), flush=True)
    recorded = {}
    fixture_path = OUTPUT/'evaluation/rollout_fixtures.json'
    if args.recorded:
        for clip in json.loads(fixture_path.read_text())['clips']:
            key = clip['path'].split('/')[0]
            with np.load(clip['output']) as source:
                start = clip['start']+4
                length = clip['steps']+1
                qs = source['qpos'][start:start+length]
                names = source['joint_names'].tolist()
                ref = np.zeros((length, 31))
                for i, name in enumerate(SDK_NAMES[:29]):
                    ref[:, i] = qs[:, 7+names.index(name)]
                all_target = source['state'][start:start+length, :, :7].copy()
                all_target[:, :, :3] += [[0, .171, .266], [0, -.171, .266]]
                target = all_target[1:]
            # Keep first seed, then expose prescribed lower-body state per tick.
            ref[1:, 15:29] = ref[0, 15:29]
            solver = TorsoQPIK()
            ref_per_tick = ref[1:].copy()
            summary = run_stream(solver, target, ref_per_tick, 1/30, out/f'recorded_{key}.npz',
                                 audit=True, feedforward=True, initial_goal=all_target[0])
            recorded[key] = dict(**summary, source=clip['output'], source_sha256=sha256(clip['output']))
            print('recorded', key, summary['accepted'], summary['converged'], flush=True)
    full = SphereGeometry(generator.model)
    imported = sorted(n for n in sys.modules if n.split('.')[0] in ['pyroki', 'igris_pyroki', 'curobo', 'igris_ik', 'torch', 'mink'])
    report = dict(protocol='offline FK integration, not mj_step or hardware', physics_steps=0,
                  hardware_commands_sent=0, execution_ready=False, modes=rows, stress=stress,
                  recorded=recorded, forbidden_runtime_imports=imported,
                  model=str(generator.model_path), model_sha256=sha256(generator.model_path),
                  collision_proxies=generator.geometry.proxies, collision_pairs=generator.geometry.pair_names,
                  clearance_m=generator.clearance, full_audit=full.provenance(),
                  source_sha256={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
                  recorded_fixture_sha256=sha256(fixture_path) if args.recorded else None,
                  environment=dict(python=sys.version, executable=sys.executable, numpy=np.__version__,
                                   mujoco=mujoco.__version__, proxsuite=proxsuite.__version__,
                                   platform=platform.platform(), processor=platform.processor(),
                                   affinity=sorted(os.sched_getaffinity(0)),
                                   blas_threads=os.environ.get('OPENBLAS_NUM_THREADS')))
    save_json(out/'summary.json', report)
    assert imported == [], imported
    print(out/'summary.json', flush=True)


if __name__ == '__main__':
    main()
