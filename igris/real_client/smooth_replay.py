"""Offline Cartesian smoothing -> torso arm IK -> bounded 50 Hz q replay.

Never constructs robot sockets. Separate stages let CPU validation run in the
isolated replay image while cuRobo planning uses the existing CUDA environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import PPoly, make_interp_spline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from replay_q import OWNED, check_joint_limits, load_replay


def clamped_curve(times, values):
    """C2 quintic interpolation, stationary at both ends."""
    values = np.asarray(values, dtype=float)
    zero = np.zeros(values.shape[1:])
    return make_interp_spline(times, values, k=5,
        bc_type=([(1, zero), (2, zero)], [(1, zero), (2, zero)]))


def continuous_quaternions(quaternions):
    result = np.asarray(quaternions, dtype=float).copy()
    result /= np.linalg.norm(result, axis=1)[:, None]
    signs = np.r_[1., np.cumprod(np.where(np.sum(result[1:]*result[:-1], axis=1) < 0, -1., 1.))]
    return result*signs[:, None]


def orientation_error(first, second):
    a = np.asarray(first)/np.linalg.norm(first, axis=-1, keepdims=True)
    b = np.asarray(second)/np.linalg.norm(second, axis=-1, keepdims=True)
    return 2*np.arccos(np.clip(np.abs(np.sum(a*b, axis=-1)), 0, 1))


def smooth_values(values, sigma_samples):
    """Zero-phase smoothing; taper the correction so both endpoint values survive."""
    values = np.asarray(values, dtype=float)
    filtered = gaussian_filter1d(values, sigma_samples, axis=0, mode='nearest')
    distance = np.minimum(np.arange(len(values)), np.arange(len(values))[::-1])
    x = np.clip(distance/max(3*sigma_samples, 1.), 0., 1.)
    blend = x**3*(10+x*(-15+6*x))
    return values + blend[:, None]*(filtered-values)


def derivative_bound(curve, order):
    """Maximum absolute spline derivative, including extrema between knots."""
    maxima = []
    low, high = curve.t[curve.k], curve.t[-curve.k-1]
    for column in range(curve.c.shape[1]):
        polynomial = PPoly.from_spline((curve.t, curve.c[:, column], curve.k)).derivative(order)
        roots = polynomial.derivative().roots(extrapolate=False)
        roots = roots[np.isfinite(roots) & (roots >= low) & (roots <= high)]
        knots = np.unique(np.clip(curve.t, low, high))
        maxima.append(np.max(np.abs(polynomial(np.r_[knots, roots]))))
    return float(max(maxima))


def source_progress(virtual_time, source_duration, ramp=1.):
    """Continuous speed/acceleration: cosine ramps around a constant-speed middle."""
    u = np.asarray(virtual_time)
    ramp = min(ramp, source_duration)
    total = source_duration+ramp
    tail = total-u
    ease = lambda x: .5*(x-ramp/np.pi*np.sin(np.pi*x/ramp))
    return np.clip(np.where(u<ramp,ease(u),np.where(u>source_duration,
                   source_duration-ease(tail),u-ramp/2)),0,source_duration)


def make_ik(dt):
    from igris_ik import IKConfig
    from igris_ik.realtime.torso_arms import TorsoArmIK
    return TorsoArmIK(IKConfig(waist_mode='fixed', control_dt_s=dt, recovery_after_frames=0,
        local_num_iters=80, null_space_weight={**IKConfig().null_space_weight, 'arm': .016},
        rest_weight=5/64, local_acceleration_weight=.001/64, local_joint_limit_weight=100000.,
        # Preserve the recorded posture branch; do not add a new elbow-out task
        # while only smoothing the existing Cartesian path.
        self_collision_cost_margin_m=.001, elbow_out_weight=0.,
        hand_axes_weight=(1, 1, 1, .5, .5, .5),
        max_hand_position_error_m=.002, max_hand_orientation_error_rad=np.deg2rad(1.)))


def batch_fk(ik, configurations):
    import torch
    active = np.ascontiguousarray(np.asarray(configurations)[:, ik.joint_map.sdk_indices])
    poses = ik.model._kinematics.get_link_poses(
        torch.as_tensor(active, dtype=torch.float32, device=ik.model.device_cfg.device).contiguous(),
        list(ik.hand_tool_frames))
    p = poses.position.detach().cpu().numpy().astype(float)
    r = poses.quaternion.detach().cpu().numpy().astype(float)
    return np.concatenate((p, r), axis=-1)


def prepare(args):
    plan = load_replay(args.recording)
    q = plan.full_q.copy()
    rows = [json.loads(s) for s in args.state_log.read_text().splitlines()]
    metadata = json.loads(args.state_log.with_name('result.json').read_text())
    offset = round(metadata['approach_duration_s']*50)
    rows = [r for r in rows if offset <= r['index'] < offset+len(q)]
    indices = np.array([r['index']-offset for r in rows])
    if not np.array_equal(indices, np.arange(len(q))):
        raise ValueError('state log must cover the complete replay, without skipped frames')
    commands = np.array([r['q'] for r in rows])
    if not np.allclose(commands[:, OWNED], q[:, OWNED], atol=1e-8, rtol=0):
        raise ValueError('state log belongs to a different command trajectory')
    unowned = np.setdiff1d(np.arange(31), OWNED)
    q[:, unowned] = np.array([r['measured_q'] for r in rows])[:, unowned]
    t = np.arange(len(q))*.02
    ik = make_ik(args.knot_dt)
    ik.lock_to(q[0])
    original = batch_fk(ik, q)
    for hand in range(2):
        original[:, hand, 3:] = continuous_quaternions(original[:, hand, 3:])
    candidates = []
    # Leave room for local IK residual and subsequent joint spline approximation.
    for sigma in (.04, .06, .08, .10, .12, .16, .20):
        candidate = original.copy()
        for hand in range(2):
            candidate[:, hand] = smooth_values(original[:, hand], sigma/.02)
            candidate[:, hand, 3:] = continuous_quaternions(candidate[:, hand, 3:])
        position = float(np.linalg.norm(candidate[:, :, :3]-original[:, :, :3], axis=-1).max())
        angle = float(orientation_error(candidate[:, :, 3:], original[:, :, 3:]).max())
        candidates.append(dict(sigma_s=sigma, position_m=position, orientation_rad=angle))
        if position <= args.position_tolerance*.5 and angle <= args.orientation_tolerance*.5:
            chosen, chosen_sigma = candidate, sigma
    if 'chosen' not in locals():
        raise ValueError(f'no Cartesian smoothing candidate within the budget: {candidates}')
    count = int(np.ceil(t[-1]/args.knot_dt))
    knots = np.linspace(0, t[-1], count+1)
    goals = np.stack([clamped_curve(t, chosen[:, h])(knots) for h in range(2)], axis=1)
    goals[:, :, 3:] /= np.linalg.norm(goals[:, :, 3:], axis=-1, keepdims=True)
    reference = np.column_stack([np.interp(knots, t, q[:, j]) for j in range(31)])
    np.savez(args.output/'prepared.npz', times=t, q=q, original=original, smooth=chosen,
             knots=knots, goals=goals, reference=reference, sigma_s=chosen_sigma)
    report = dict(hardware_executed=False, frame='torso', source=str(args.recording.resolve()),
        source_sha256=hashlib.sha256(args.recording.read_bytes()).hexdigest(),
        state_log=str(args.state_log.resolve()), sigma_s=chosen_sigma, candidates=candidates,
        knot_count=len(knots), original_duration_s=float(t[-1]))
    (args.output/'prepare.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


def solve(args):
    from igris_ik.geometry import Pose, UpperBodyTargets
    from igris_ik.ik import _set_rest_target
    data = np.load(args.output/'prepared.npz')
    times, goals, reference = data['knots'], data['goals'], data['reference']
    ik = make_ik(float(times[1]-times[0]))
    ik.lock_to(reference[0]); ik.warmup(reference[0])
    posture = smooth_values(data['q'][:,15:29], float(data['sigma_s'])/.02)
    posture = np.column_stack([np.interp(times, data['times'], posture[:,j]) for j in range(14)])
    initial = ik.forward(reference[0])
    if not ik.check_configuration(reference[0], initial, update_warm_start=True).success:
        raise ValueError('invalid starting posture')
    frames = [reference[0].copy()]
    residuals, elapsed, optimized = [], [], []
    for index in range(1, len(times)):
        target = UpperBodyTargets(*(Pose(g[:3], g[3:]) for g in goals[index]))
        seed = reference[index].copy()
        seed[15:29] = posture[index]
        # Use the recorded branch as a soft redundancy reference, rather than
        # steadily pulling a replay toward the package's unrelated home posture.
        rest = seed.copy(); rest[15:29] = posture[index]
        ik._rest_target = ik.joint_map.sdk_to_active(rest)
        _set_rest_target(ik._local, ik._rest_target)
        started = time.perf_counter()
        # This is an offline refinement of known valid q, not blind pose IK.
        # Re-anchor each seed to the recorded branch to avoid accumulated drift.
        initial = ik.check_configuration(seed, target)
        needs_solve = (not initial.success or initial.diagnostics.max_hand_position_error_m > .0002
                       or initial.diagnostics.max_hand_orientation_error_rad > np.deg2rad(.05))
        if needs_solve:
            if not ik.check_configuration(seed, ik.forward(seed), update_warm_start=True).success:
                seed = reference[index].copy()
                if not ik.check_configuration(seed, ik.forward(seed), update_warm_start=True).success:
                    raise ValueError(f'invalid recorded IK seed at knot {index}')
            result = ik.solve(seed, target)
        else:
            result = initial
        # Offline refinement may take several local iterations at the same goal.
        # Only geometrically valid residual failures may seed another iteration.
        for _ in range(2):
            if result.success or not set(result.reasons) <= {'hand_position_residual', 'hand_orientation_residual'}:
                break
            seed = result.q_sdk.copy()
            if not ik.check_configuration(seed, ik.forward(seed), update_warm_start=True).success:
                break
            result = ik.solve(seed, target)
        if not result.success:
            np.savez(args.output/'failed_ik.npz', index=index, seed=seed, target=goals[index],
                     q=result.q_sdk, completed_q=np.asarray(frames))
            raise ValueError(f'IK knot {index}/{len(times)}: {result.reasons}; {result.diagnostics}')
        frames.append(result.q_sdk.copy())
        elapsed.append(time.perf_counter()-started)
        residuals.append((result.diagnostics.max_hand_position_error_m,
                          result.diagnostics.max_hand_orientation_error_rad))
        optimized.append(needs_solve)
        if index % 100 == 0:
            print(f'IK {index}/{len(times)} max_position_mm={1000*np.max(np.asarray(residuals)[:,0]):.3f}', flush=True)
    np.savez(args.output/'ik_knots.npz', times=times, q=np.asarray(frames),
             residuals=residuals, solve_seconds=elapsed, optimized=optimized)


def finalize(args):
    from igris_ik.assets import HAND_TOOL_FRAMES, FIXED_HAND_JOINT_VALUES
    from igris_ik.model import source_urdf, model_yaml
    from igris_ik.robot_geometry import RobotGeometry
    prepared = np.load(args.output/'prepared.npz')
    solved = np.load(args.output/'ik_knots.npz')
    knots, ik_q = solved['times'], solved['q']
    # Arms follow Cartesian IK; waist stays a separately prescribed scalar path.
    curve = make_interp_spline(knots, ik_q[:, OWNED], k=5)
    raw_bounds = np.array([derivative_bound(curve, i) for i in (1,2,3)])
    ramp=min(1.,knots[-1])
    ramp_a=np.pi/(2*ramp); ramp_j=np.pi**2/(2*ramp**2)
    bounds=np.array([raw_bounds[0],raw_bounds[1]+raw_bounds[0]*ramp_a,
                     raw_bounds[2]+3*raw_bounds[1]*ramp_a+raw_bounds[0]*ramp_j])
    scale = max(1., bounds[0]/args.velocity, np.sqrt(bounds[1]/args.acceleration),
                np.cbrt(bounds[2]/args.jerk))*1.02
    virtual_duration=knots[-1]+ramp
    intervals = int(np.ceil(virtual_duration*scale*50))
    scale = intervals/(50*virtual_duration)
    stamps = np.arange(intervals+1)*.02
    progress = source_progress(stamps/scale,knots[-1],ramp)
    output = np.zeros((len(stamps),31)); output[:,OWNED] = curve(progress)
    check_joint_limits(output)
    derivative_signals = [np.diff(output[:,OWNED], n=i, axis=0)/.02**i for i in (1,2,3)]
    sampled_bounds = [float(np.abs(values).max()) for values in derivative_signals]
    if np.any(np.asarray(sampled_bounds) > np.array([args.velocity,args.acceleration,args.jerk])*(1+1e-6)):
        raise ValueError(f'sampled derivative limits exceeded: {sampled_bounds}')
    reference = np.column_stack([np.interp(progress, prepared['times'], prepared['q'][:,j]) for j in range(31)])
    geometry = RobotGeometry()
    original_geometry = RobotGeometry()
    errors, pelvis_errors, ee_poses = [], [], []
    previous = reference[0].copy(); previous[OWNED]=output[0,OWNED]
    for index,(command,base) in enumerate(zip(output,reference)):
        physical=base.copy(); physical[OWNED]=command[OWNED]
        reason=geometry.command_guard(previous,physical)
        if reason:
            raise ValueError(f'final collision corridor {index}: {reason}')
        # command_guard leaves FK at the candidate configuration.
        original_geometry.update(base)
        row, pelvis_row, poses=[], [], []
        for frame in HAND_TOOL_FRAMES:
            for root, destination in [('torso',row),('base_link',pelvis_row)]:
                tf=geometry.urdf.get_transform(frame,root)
                original_tf=original_geometry.urdf.get_transform(frame,root)
                rotation=Rotation.from_matrix(tf[:3,:3]).as_quat()[[3,0,1,2]]
                original_rotation=Rotation.from_matrix(original_tf[:3,:3]).as_quat()[[3,0,1,2]]
                if root == 'torso':
                    poses.append(np.r_[tf[:3,3],rotation])
                destination.append((np.linalg.norm(tf[:3,3]-original_tf[:3,3]),
                                    orientation_error(rotation,original_rotation)))
        errors.append(row)
        pelvis_errors.append(pelvis_row)
        ee_poses.append(poses)
        both=np.asarray(row+pelvis_row)
        if np.max(both[:,0])>args.position_tolerance or np.max(both[:,1])>args.orientation_tolerance:
            raise ValueError(f'final Cartesian error {index}: torso={row}, pelvis={pelvis_row}')
        previous=physical
        if index%1000==0:
            print(f'validate {index}/{len(stamps)}',flush=True)
    error=np.asarray(errors); pelvis_error=np.asarray(pelvis_errors)
    report=dict(hardware_executed=False, physics_executed=False, frame='torso',
        time_scale=scale, duration_s=float(stamps[-1]), samples=len(stamps),
        cartesian_knots=len(knots), optimized_knots=int(np.count_nonzero(solved['optimized'])),
        seed_accepted_knots=int(len(knots)-1-np.count_nonzero(solved['optimized'])),
        continuous_derivative_bounds=(bounds/np.array([scale,scale**2,scale**3])).tolist(),
        sampled_derivative_maxima=sampled_bounds,
        start_end_speed_rad_s=[float(np.max(np.abs(derivative_signals[0][i]))) for i in (0,-1)],
        max_position_error_m=float(error[:,:,0].max()), max_orientation_error_rad=float(error[:,:,1].max()),
        max_pelvis_position_error_m=float(pelvis_error[:,:,0].max()),
        max_pelvis_orientation_error_rad=float(pelvis_error[:,:,1].max()),
        collision_corridors=len(stamps), collision_pair_clearance_m=2*geometry.buffer_m,
        position_tolerance_m=args.position_tolerance, orientation_tolerance_rad=args.orientation_tolerance,
        source_sha256=hashlib.sha256(args.recording.read_bytes()).hexdigest(),
        model_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_urdf(),model_yaml())},
        fixed_hand_joint_values=FIXED_HAND_JOINT_VALUES,
        lower_body_validation='recorded measured posture; runtime must recheck current posture',
        collision_validation='buffered sphere corridors sampled at <=0.01 rad; no continuous collision proof')
    # Export only after every frame passes. The original file is never overwritten.
    destination=args.output/'smoothed_replay.npz'
    with destination.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, q_command_rad=output[:,OWNED], command_t_s=stamps,
            command_sdk_indices=OWNED, mode=np.full(len(stamps),'FOLLOWING'), trip=np.full(len(stamps),''),
            source_time_s=progress, frame='torso', q_full_reference=reference,
            ee_pose_torso=np.asarray(ee_poses),
            position_error_m=error[:,:,0], orientation_error_rad=error[:,:,1],
            pelvis_position_error_m=pelvis_error[:,:,0], pelvis_orientation_error_rad=pelvis_error[:,:,1])
    load_replay(destination.with_suffix('.tmp'))
    destination.with_suffix('.tmp').replace(destination)
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--state-log',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=('prepare','solve','finalize'),required=True)
    parser.add_argument('--knot-dt',type=float,default=.10)
    parser.add_argument('--position-tolerance',type=float,default=.005)
    parser.add_argument('--orientation-tolerance',type=float,default=np.deg2rad(2.))
    parser.add_argument('--velocity',type=float,default=.3)
    parser.add_argument('--acceleration',type=float,default=1.)
    parser.add_argument('--jerk',type=float,default=5.)
    args=parser.parse_args()
    if args.recording.resolve()==(args.output/'smoothed_replay.npz').resolve():
        parser.error('output must not overwrite the input recording')
    for name in ('knot_dt','position_tolerance','orientation_tolerance','velocity','acceleration','jerk'):
        value=getattr(args,name)
        if not np.isfinite(value) or value<=0:
            parser.error(f'{name} must be finite and positive')
    args.output.mkdir(parents=True,exist_ok=True)
    globals()[args.stage](args)


if __name__=='__main__':
    main()
