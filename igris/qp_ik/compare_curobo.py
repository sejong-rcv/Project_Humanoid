"""Matched-input comparison of QP IK and the existing cuRobo VR torso solver.

Run each backend in its own installed environment. There is no robot transport.
All candidates are scored with the same independent MuJoCo FK and sphere audit.
"""
import argparse
from collections import Counter
from dataclasses import fields
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from igris.hl_ik.common import ROOT, OUTPUT, SDK_NAMES, EE_NAMES, save_json, sha256
from igris.hl_ik.geometry import SphereGeometry


PREVIOUS = ROOT/'outputs/torso_qp_ik_20260915/final'


def stats(values):
    if len(values) == 0:
        return {key: None for key in ['p50', 'p95', 'p99', 'max']}
    return dict(zip(['p50', 'p95', 'p99', 'max'], map(float, np.percentile(values, [50, 95, 99, 100]))))


def prepare(out):
    inputs = out/'inputs'
    inputs.mkdir(parents=True, exist_ok=False)
    sources = [('smooth', PREVIOUS/'stream_weighted.npz')]
    sources += [(p.stem, p) for p in sorted(PREVIOUS.glob('recorded_*.npz'))]
    manifest = {}
    for name, source in sources:
        with np.load(source) as z:
            goals, reference, dt = z['goals'], z['reference'], float(z['dt'])
        # For recorded inputs the previous target is available in the original
        # fixture; retain it to avoid a fabricated first-frame target velocity.
        initial_goal = goals[0].copy()
        if name.startswith('recorded_'):
            key = name.removeprefix('recorded_')
            clips = json.loads((OUTPUT/'evaluation/rollout_fixtures.json').read_text())['clips']
            clip = next(c for c in clips if c['path'].split('/')[0] == key)
            with np.load(clip['output']) as data:
                initial_goal = data['state'][clip['start']+4, :, :7].copy()
                initial_goal[:, :3] += [[0, .171, .266], [0, -.171, .266]]
        path = inputs/(name+'.npz')
        np.savez_compressed(path, goals=goals, reference=reference, initial_goal=initial_goal,
                            initial_q=reference[0], dt=dt, sdk_names=SDK_NAMES)
        manifest[name] = dict(input=str(path), input_sha256=sha256(path), frames=len(goals), dt=dt,
                              source=str(source), source_sha256=sha256(source))
    save_json(out/'inputs.json', manifest)
    print('prepared', len(manifest), 'scenarios', sum(x['frames'] for x in manifest.values()), 'frames', flush=True)


class Evaluator:
    def __init__(self):
        self.path = OUTPUT/'model/igris_c_rcv_hand_torso.xml'
        self.model = mujoco.MjModel.from_xml_path(str(self.path))
        self.data = mujoco.MjData(self.model)
        self.address = [self.model.joint(n).qposadr[0] for n in SDK_NAMES[:29]]
        self.body_ids = [self.model.body(n).id for n in EE_NAMES]
        self.geometry = SphereGeometry(self.model)

    def fk(self, q):
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.address] = q[:29]
        mujoco.mj_kinematics(self.model, self.data)
        return np.array([np.r_[self.data.xpos[b], Rotation.from_matrix(self.data.xmat[b].reshape(3, 3)).as_quat(scalar_first=True)] for b in self.body_ids])

    def score(self, q, goals):
        poses = self.fk(q)
        position = np.linalg.norm(poses[:, :3]-goals[:, :3], axis=1).max()
        angle = (Rotation.from_quat(poses[:, 3:], scalar_first=True)
                 * Rotation.from_quat(goals[:, 3:], scalar_first=True).inv()).magnitude().max()
        return float(position), float(angle), self.geometry.collision(self.data)


def curobo_config(dt):
    from igris_ik.ik_config import IKConfig
    # Existing vr_teleop.py controller-only recipe. Only rate and maximum arm
    # speed are matched to QP; common pose scoring is performed independently.
    return IKConfig(waist_mode='fixed', neck_mode='fixed', control_dt_s=dt,
        velocity_limit_rad_s={'arm': 1.5, 'waist': 1.5, 'neck': 3.},
        null_space_weight={'waist_yaw': .1, 'waist_pitch': .2, 'waist_roll': .2, 'arm': .016, 'neck': .05},
        rest_weight=5/64, local_acceleration_weight=.001/64, local_num_iters=40,
        local_joint_limit_weight=100000., self_collision_cost_margin_m=.001,
        hand_axes_weight=(1., 1., 1., .5, .5, .5), recovery_after_frames=0,
        elbow_out_weight=.05, elbow_out_offset_m=.06, third_keypoint='torso',
        torso_yaw_only=True, torso_axes_weight=(0., 0., 0., 2.5, 2.5, .625))


def target_twist(current, previous, dt):
    twist = np.empty((2, 6))
    twist[:, :3] = (current[:, :3]-previous[:, :3])/dt
    twist[:, 3:] = (Rotation.from_quat(current[:, 3:], scalar_first=True)
                   * Rotation.from_quat(previous[:, 3:], scalar_first=True).inv()).as_rotvec()/dt
    return twist


def solve_all(out, backend, scenario=None):
    destination = out/backend
    destination.mkdir(exist_ok=True)
    evaluator = Evaluator()
    manifest = json.loads((out/'inputs.json').read_text())
    cache = {}
    summaries = {}
    for name, meta in manifest.items():
        if scenario is not None and name != scenario:
            continue
        output = destination/(name+'.npz')
        if output.exists():
            raise FileExistsError(output)
        with np.load(meta['input']) as data:
            goals, reference = data['goals'], data['reference']
            q = data['initial_q'].copy()
            previous_goal = data['initial_goal'].copy()
            dt = float(data['dt'])
        seed = q.copy()
        if dt not in cache:
            start = perf_counter()
            if backend == 'qp':
                from .solver import TorsoQPIK
                ik = TorsoQPIK()
                config = dict(mode=ik.mode, velocity_limit=ik.velocity_limit, collision='7 capsules / 17 pairs')
            else:
                import torch
                from igris_ik.geometry import Pose, UpperBodyTargets
                from igris_ik.realtime.torso_arms import TorsoArmIK
                cfg = curobo_config(dt)
                ik = TorsoArmIK(cfg)
                config = {f.name: dict(v) if hasattr(v, 'items') else v for f in fields(cfg) if (v := getattr(cfg, f.name)) is not None}
                ik.lock_to(q)
                ik.warmup(q)
                torch.cuda.synchronize()
            cache[dt] = (ik, config, (perf_counter()-start)*1000)
            print(backend, 'initialized dt', dt, 'ms', cache[dt][2], flush=True)
        ik, config, startup_ms = cache[dt]
        seed_reasons = []
        if backend == 'curobo':
            ik.lock_to(q)
            baseline_fk = ik.forward(q)
            actual = np.array([np.r_[p.position, p.wxyz] for p in [baseline_fk.left, baseline_fk.right]])
            independent = evaluator.fk(q)
            fk_error = np.linalg.norm(actual[:, :3]-independent[:, :3], axis=1).max()
            angle_error = (Rotation.from_quat(actual[:, 3:], scalar_first=True)
                           * Rotation.from_quat(independent[:, 3:], scalar_first=True).inv()).magnitude().max()
            if fk_error > 1e-5 or angle_error > 1e-4:
                raise RuntimeError(f'cuRobo/independent FK mismatch: {fk_error}, {angle_error}')
            initial = ik.check_configuration(q, baseline_fk, update_warm_start=True)
            if not initial.success:
                # Do not clip a supplied pose or start a global jump to hide a
                # rejected initial state. Account for the entire clip as holds.
                seed_reasons = list(initial.reasons) or ['initialization_rejected']
                print(backend, name, 'seed rejected', seed_reasons, flush=True)
        else:
            # Warmup QP matrices only; no warmup output is fed into the seed.
            for _ in range(10):
                ik.step(evaluator.fk(q), q, dt=dt)
            fk_error = angle_error = 0.
        commands, candidates, times, scores, accepts, reasons, audit, globals_used = [], [], [], [], [], [], [], []
        previous_velocity = np.zeros(14)
        solve_called = []
        for i, goal in enumerate(goals):
            q[:15] = reference[i, :15]
            if seed_reasons:
                candidate, accepted = q.copy(), False
                reason, elapsed = 'invalid_seed:'+'|'.join(seed_reasons), np.nan
                globals_used.append(False)
            elif backend == 'curobo':
                target = UpperBodyTargets(Pose(goal[0, :3], goal[0, 3:]), Pose(goal[1, :3], goal[1, 3:]))
                torch.cuda.synchronize()
                start = perf_counter()
                result = ik.solve(q, target)
                torch.cuda.synchronize()
                elapsed = (perf_counter()-start)*1000
                candidate = result.q_sdk.copy()
                accepted, reason = result.feasible, '|'.join(result.reasons) or 'ok'
                globals_used.append(result.diagnostics.used_global)
            else:
                twist = target_twist(goal, previous_goal, dt)
                start = perf_counter()
                result = ik.step(goal, q, dt=dt, posture=seed[15:29], previous_velocity=previous_velocity,
                                 target_twist=twist, position_tolerance=.005, orientation_tolerance=np.deg2rad(2))
                elapsed = (perf_counter()-start)*1000
                candidate = result.q.copy()
                accepted, reason = result.accepted, result.reason
                globals_used.append(False)
            previous_goal = goal.copy()
            solve_called.append(not seed_reasons)
            candidates.append(candidate.copy())
            if not np.allclose(candidate[np.r_[:15, 29:31]], q[np.r_[:15, 29:31]], atol=1e-7, rtol=0):
                raise RuntimeError('IK modified caller-owned joints')
            new = candidate if accepted else q.copy()
            previous_velocity = (new[15:29]-q[15:29])/dt
            q = new.copy()
            p, a, hit = evaluator.score(q, goal)
            scores.append([p, a])
            commands.append(q.copy())
            times.append(elapsed)
            accepts.append(accepted)
            reasons.append(reason)
            if hit:
                audit.append(dict(frame=i, **hit))
        commands, scores, times = np.array(commands), np.array(scores), np.array(times)
        velocity = np.diff(np.vstack([seed, commands])[:, 15:29], axis=0)/dt
        np.savez_compressed(output, q=commands, candidate=candidates, goals=goals, reference=reference,
                            initial_q=seed, dt=dt, errors=scores, elapsed_ms=times, accepted=accepts,
                            reasons=reasons, used_global=globals_used, solve_called=solve_called, sdk_names=SDK_NAMES)
        pose_ok = (scores[:, 0] <= .005) & (scores[:, 1] <= np.deg2rad(2))
        summary = dict(frames=len(goals), accepted=sum(accepts), holds=len(goals)-sum(accepts),
            pose_pass=int((pose_ok & np.asarray(accepts)).sum()), geometric_pose_pass=int(pose_ok.sum()),
            position_mm=stats(scores[:, 0]*1000), angle_deg=stats(np.rad2deg(scores[:, 1])),
            solve_ms=stats(times[np.asarray(solve_called)]), solve_calls=sum(solve_called),
            seed_rejection_reasons=seed_reasons, deadline_exceeded=int((times > dt*1000).sum()),
            joint_velocity_max=float(np.abs(velocity).max()), reasons=dict(Counter(reasons)),
            detailed_collision_frames=len(audit), detailed_hits=audit, used_global=sum(globals_used),
            initialization_ms=startup_ms, fk_position_parity_m=float(fk_error), fk_angle_parity_rad=float(angle_error),
            config=config, input_sha256=meta['input_sha256'], backend=backend,
            protocol='one IK step per recorded input; infeasible candidates hold; pose failures counted without suppressing valid partial steps',
            timing='backend API + synchronized CUDA completion if used; excludes common post-hoc FK/sphere audit and target construction')
        save_json(output.with_suffix('.json'), summary)
        summaries[name] = summary
        print(backend, name, 'accepted', summary['accepted'], 'pose', summary['pose_pass'],
              'p95 ms', summary['solve_ms']['p95'], flush=True)
    sources = [Path(__file__), ROOT/'igris/qp_ik/solver.py', ROOT/'igris/qp_ik/collision.py']
    sources += [ROOT/'igris/igris_curobo/src/igris_ik'/p for p in ['ik.py', 'ik_config.py', 'model.py', 'robot_geometry.py', 'realtime/torso_arms.py', 'realtime/vr_teleop.py']]
    save_json(destination/'manifest.json', dict(results=summaries, model_sha256=sha256(evaluator.path),
              source_sha256={str(p):sha256(p) for p in sources}, full_geometry=evaluator.geometry.provenance(),
              physics_steps=0, hardware_commands_sent=0, execution_ready=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'solve'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['qp', 'curobo'])
    parser.add_argument('--scenario')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output.resolve())
    else:
        if args.backend is None:
            parser.error('solve requires --backend')
        solve_all(args.output.resolve(), args.backend, args.scenario)
