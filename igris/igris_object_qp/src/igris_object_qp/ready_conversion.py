"""Offline conversion of aligned READY recordings for the operator GUI.

No DDS, Robot, torque, or motion session is created here. The same arm limits
and forward/reverse planner as the operator are used, not a second controller.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex

import numpy as np
from igris_core import URDF_JOINT_NAMES

from .core_limits import CoreArmLimits
from .ready_trial import READY_CONVERTED_VELOCITY_RAD_S, plan_operator_ready
from .skill_recording import adapt_aligned_ready, validate


def convert_recording(data, *, max_correction_deg=5., time_scale=1.,
                      velocity_rad_s=READY_CONVERTED_VELOCITY_RAD_S):
    """Return a normalized recording and auditable correction report.

    Scalar clipping and nearest feasible wrist Roll/Pitch projection condition
    positions only. Stretch only intervals above 95% of the velocity limit;
    no geometric smoothing, dropped samples, or whole-recording slowdown.
    A large correction or missing moving interval is rejected, not concealed.
    """
    if not np.isfinite(max_correction_deg) or max_correction_deg < 0:
        raise ValueError('max_correction_deg must be finite and non-negative')
    if not np.isfinite(time_scale) or time_scale < 1:
        raise ValueError('time_scale must be finite and >= 1 (no speed-up)')
    if not np.isfinite(velocity_rad_s) or not 0 < velocity_rad_s <= READY_CONVERTED_VELOCITY_RAD_S:
        raise ValueError('velocity_rad_s must be finite and in (0, 1] rad/s')
    result = deepcopy(data)
    if result.get('schema') == 'igris-ready-bimanual-sequence-v1':
        result = adapt_aligned_ready(result)
    else:
        validate(result)
    if result.get('ready_execution_error'):
        raise ValueError(result['ready_execution_error'])
    if len(result['samples']) < 2:
        raise ValueError('READY needs a sequence of at least two samples, not a single pose')

    times = np.asarray([s['t_s'] for s in result['samples']], float)
    original = np.asarray([s['q31'] for s in result['samples']], float)
    limits = CoreArmLimits()
    corrected = original.copy()
    corrected[:, 15:29] = np.clip(corrected[:, 15:29], limits.lower, limits.upper)
    scalar_changed = np.any(corrected != original, axis=1)
    wrist_changed = []
    for i, pose in enumerate(corrected):
        corrected[i], info = limits.project_wrist_target(pose)
        wrist_changed.append(info['applied'])
        limits.validate(corrected[i])

    delta = corrected[:, 15:29] - original[:, 15:29]
    max_delta = float(np.max(np.abs(delta)))
    if max_delta > np.deg2rad(max_correction_deg) + 1e-12:
        i, j = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
        raise ValueError(
            f'{URDF_JOINT_NAMES[j+15]} at {times[i]:.6f}s needs '
            f'{np.rad2deg(max_delta):.4f} deg correction; '
            f'conversion budget={max_correction_deg:g} deg. Inspect the recording first.')
    base_times = times*time_scale
    base_dt = np.diff(base_times)
    step_distance = np.max(np.abs(np.diff(corrected[:, 15:29], axis=0)), axis=1)
    target_velocity = .95*velocity_rad_s
    required_dt = step_distance/target_velocity
    stretched = required_dt > base_dt
    output_times = (np.r_[0., np.cumsum(np.maximum(base_dt, required_dt))]
                    if stretched.any() else base_times.copy())
    timing = dict(method='per-interval velocity-limited retiming; unchanged geometric path',
        velocity_limit_rad_s=float(velocity_rad_s), target_velocity_rad_s=float(target_velocity),
        stretched_intervals=int(stretched.sum()),
        added_duration_s=float(output_times[-1]-base_times[-1]),
        peak_source_segment_rad_s=float(np.max(step_distance/base_dt)),
        peak_output_segment_rad_s=float(np.max(step_distance/np.diff(output_times))))
    for row, pose, t in zip(result['samples'], corrected, output_times):
        row['q31'] = pose.tolist()
        row['t_s'] = float(t)
    result['replay_velocity_limit_rad_s'] = float(velocity_rad_s)

    # Use exactly the operator READY/GoTOHome preflight and 10ms resampling.
    # Endpoint origins deliberately exclude unknown live entry poses.
    plans = {}
    for direction, reverse in (('ready', False), ('goto_home', True)):
        origin = corrected[-1 if reverse else 0]
        try:
            plan = plan_operator_ready(result, origin, reverse=reverse)
        except ValueError as exc:
            raise ValueError(f'{direction} preflight failed after velocity conditioning: {exc}') from exc
        for arms in plan.playback_poses:
            pose = origin.copy()
            pose[15:29] = arms
            limits.validate(pose)
        plans[direction] = dict(
            checked=True, peak_velocity_rad_s=plan.peak,
            replay_steps=len(plan.playback_times)-1, duration_s=plan.duration,
            initial_live_connection_checked=False)

    joint_report = []
    changes = []
    for j, name in enumerate(URDF_JOINT_NAMES[15:29]):
        changed = np.abs(delta[:, j]) > 1e-12
        joint_report.append(dict(
            joint_index=j+15, joint_name=name, changed_samples=int(changed.sum()),
            max_correction_rad=float(np.max(np.abs(delta[:, j]))),
            max_correction_deg=float(np.rad2deg(np.max(np.abs(delta[:, j]))))))
    for i in np.flatnonzero(np.any(np.abs(delta) > 1e-12, axis=1)):
        joints = np.flatnonzero(np.abs(delta[i]) > 1e-12) + 15
        changes.append(dict(sample_index=int(i), source_t_s=float(times[i]),
            output_t_s=float(output_times[i]),
            joint_indices=joints.tolist(), before_rad=original[i, joints].tolist(),
            after_rad=corrected[i, joints].tolist()))
    report = dict(
        schema='igris-ready-conversion-report-v1', created_utc=datetime.now(timezone.utc).isoformat(),
        input_schema=data['schema'], sample_count=len(times),
        source_duration_s=float(times[-1]), output_duration_s=float(output_times[-1]),
        timing=timing, source_times_s=times.tolist(), output_times_s=output_times.tolist(),
        time_scale=float(time_scale), max_correction_budget_deg=float(max_correction_deg),
        scalar_corrected_samples=int(scalar_changed.sum()),
        wrist_corrected_samples=int(sum(wrist_changed)),
        corrected_samples=len(changes), max_correction_deg=float(np.rad2deg(max_delta)),
        joints=joint_report, changes=changes,
        limits=dict(joint_indices=list(range(15, 29)), lower_rad=limits.lower.tolist(),
            upper_rad=limits.upper.tolist(), wrist_safe_set_coefficient=limits.safe_set.coefficient,
            wrist_matrix=limits.matrix.tolist(), wrist_bound=limits.bound.tolist(),
            replay_velocity_rad_s=float(velocity_rad_s)),
        preflight=plans,
        unchecked=['live entry pose/connection', 'self/environment collision',
                   'acceleration/torque/load', 'hardware tracking'],
        robot_commands_sent=False)
    result.update(schema='igris-ready-workflow-v1', units='rad',
        controlled_joint_indices=list(range(15, 29)), interpolation='linear',
        sample_count=len(times), duration_s=float(output_times[-1]),
        trajectory_validated=False, collision_validated=False,
        time_policy=f'source timestamps multiplied by {time_scale:g}, then shared-clock velocity-limited '
                    'retiming; no geometric smoothing or dropped samples',
        note='Offline arm position conditioning; non-arm coordinates are display context only. '
             'No collision/hardware validation or automatic execution. See conversion report.',
        conversion={k: report[k] for k in (
            'created_utc', 'input_schema', 'source_duration_s', 'output_duration_s',
            'time_scale', 'timing', 'max_correction_budget_deg', 'corrected_samples',
            'max_correction_deg', 'preflight', 'unchecked')})
    return validate(result), report


def convert_file(source, output=None, **options):
    """Write a new READY and sidecar report exclusively; never overwrite inputs."""
    source = Path(source).resolve()
    output = (Path(output) if output is not None else
              source.with_name(source.stem + '_operator_ready.json')).resolve()
    report_path = output.with_suffix('.report.json')
    if source in (output, report_path) or output == report_path:
        raise ValueError('Source, output and report must be different files')
    for path in (output, report_path):
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite {path}; choose a new --output')
    raw = source.read_bytes()
    result, report = convert_recording(json.loads(raw), **options)
    provenance = dict(path=str(source), sha256=hashlib.sha256(raw).hexdigest())
    result['conversion']['input_file'] = provenance
    result['conversion']['report_path'] = str(report_path)
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    report.update(input_file=provenance, output_file=dict(
        path=str(output), sha256=hashlib.sha256(encoded.encode()).hexdigest()))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write evidence first. If the output cannot be created, only a report remains;
    # an old READY is never replaced, even during a concurrent conversion.
    with report_path.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write('\n')
    with output.open('x', encoding='utf-8') as handle:
        handle.write(encoded)
    return output, report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Merged q14 or existing workflow q31 recording')
    parser.add_argument('--output', type=Path, help='New READY path (default: <source>_operator_ready.json)')
    parser.add_argument('--max-correction-deg', type=float, default=5.,
                        help='Reject larger per-joint position corrections (default: 5 deg)')
    parser.add_argument('--time-scale', type=float, default=1.,
                        help='Optional duration multiplier >= 1, before local velocity retiming')
    parser.add_argument('--velocity-rad-s', type=float, default=READY_CONVERTED_VELOCITY_RAD_S,
                        help='Replay limit in (0, 1] rad/s; condition to 95%% of this limit')
    args = parser.parse_args(argv)
    try:
        output, report_path = convert_file(args.source, args.output,
            max_correction_deg=args.max_correction_deg, time_scale=args.time_scale,
            velocity_rad_s=args.velocity_rad_s)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'Conversion failed (no robot commands): {exc}\n')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    print(f'READY {output}\nREPORT {report_path}')
    print(f"Samples={report['sample_count']}, duration={report['output_duration_s']:.6f}s, "
          f"corrected={report['corrected_samples']}, max={report['max_correction_deg']:.4f} deg")
    print(f"Timing: {report['source_duration_s']:.6f}s -> {report['output_duration_s']:.6f}s; "
          f"{report['timing']['stretched_intervals']} intervals stretched, "
          f"limit={report['limits']['replay_velocity_rad_s']:.3f} rad/s")
    for joint in report['joints']:
        if joint['changed_samples']:
            print(f"  {joint['joint_name']}: {joint['changed_samples']} samples, "
                  f"max {joint['max_correction_deg']:.4f} deg")
    for direction, check in report['preflight'].items():
        print(f"  {direction}: peak {check['peak_velocity_rad_s']:.6f} rad/s (PASS)")
    print('OFFLINE ONLY: no collision, live entry pose or hardware validation.')
    print('GUI preview (add --allow-real-hold only for explicitly armed real operation):')
    print(shlex.join(['uv', 'run', 'python', '-m', 'igris_object_qp.operator_gui',
                      '--config', 'config/operator_8125.json', '--ready', str(output)]))


if __name__ == '__main__':
    main()
