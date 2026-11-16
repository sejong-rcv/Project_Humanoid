"""Recording pose targets executed by the already attached Core Motion owner."""
import math
import time
from pathlib import Path

import numpy as np
from igris_core import URDF_JOINT_NAMES
from igris_core.core.robot import _finite_vector, _require_safe, _uses_motor_space
from igris_core.safety.layers import SafetyViolation

from .ready_gains import enter_ready_gains
from .simulator_ipc import read_packet, write_packet

ARMS = tuple(range(15, 29))
UPPER = (0, 1, 2, *ARMS)
ACTIONS = ('pre_pick', 'post_grasp_place', 'return_home', 'init_pose')


def fresh(packet, now, seconds):
    stamp = packet.get('at') if isinstance(packet, dict) else None
    return type(stamp) in (int, float) and math.isfinite(stamp) and 0 <= now-stamp <= seconds


def validate_request(request):
    if not isinstance(request, dict) or request.get('schema') != 'igris-record-motion-v1':
        raise ValueError('invalid recording motion schema')
    action = request.get('action')
    if action not in ACTIONS:
        raise ValueError('unknown recording motion')
    segments = request.get('segments')
    expected = 2 if action in ('post_grasp_place', 'return_home') else 1
    if not isinstance(segments, list) or len(segments) != expected:
        raise ValueError('invalid recording motion segments')
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError('invalid recording motion segment')
        targets = segment.get('targets')
        axes = UPPER if action == 'init_pose' else ((0,) if action == 'pre_pick' or index else ARMS)
        if (not isinstance(targets, dict) or set(targets) != set(map(str, axes))
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in targets.values())):
            raise ValueError('recording motion needs finite, scoped waist/arm targets')
        arrival = [] if action == 'post_grasp_place' and index == 0 else (
            [0, 1, 2] if action == 'post_grasp_place' else list(UPPER))
        if segment.get('arrival_axes') != arrival:
            raise ValueError('invalid recording motion arrival rule')
    start = request.get('required_start')
    if action == 'pre_pick':
        if (not isinstance(start, dict) or set(start) != set(map(str, ARMS))
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in start.values())):
            raise ValueError('Pre Pick requires the Home arm reference')
    elif start is not None:
        raise ValueError('unexpected start constraint')
    limits = request.get('limits')
    if not isinstance(limits, dict):
        raise ValueError('recording motion limits required')
    for name, maximum in (('velocity', 3.5), ('acceleration', 3.), ('jerk', 100.)):
        value = limits.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError('invalid recording motion '+name+' limit')
    tolerance = request.get('start_tolerance')
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or not 0 < tolerance <= .2:
        raise ValueError('invalid arrival tolerance')
    stop_file = request.get('stop_file')
    if not isinstance(stop_file, str) or not Path(stop_file).is_absolute():
        raise ValueError('absolute operator stop file required')


class RecordMotionWarning(RuntimeError):
    """Cancel this pose sequence while keeping a healthy existing sender."""


def measured_position(motion, *, exclusive=False, recording=False):
    state = motion._backend.snapshot()
    _require_safe(state, mode=motion._active_mode, profile=motion._execution_profile,
                  allow_other_writer=motion._overlay_external_command and not exclusive)
    if exclusive:
        if state.get('other_writer') is not False:
            raise RuntimeError('another LowCmd writer is active')
        if hasattr(motion._backend, '_lowcmd_sub'):
            reader = getattr(motion._backend._lowcmd_sub, '_reader', None)
            writer = getattr(getattr(motion._backend, '_pub', None), '_writer', None)
            if reader is None or writer is None:
                raise RuntimeError('LowCmd owner/observer unavailable')
            # Preserve Record Studio's endpoint check, including silent foreign publishers.
            if any(handle != writer.instance_handle for handle in reader.get_matched_publications()):
                raise RuntimeError('foreign LowCmd endpoint; stop the other writer before reconnecting')
    if recording:
        ages = state.get('ages_s')
        if ages is not None:
            for source, limit in (('lowstate', .15), ('robotstate', 2.), ('status', 2.)):
                age = ages.get(source)
                if type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age <= limit:
                    raise RecordMotionWarning('stale recording motion telemetry: '+source)
    motor = _finite_vector(state.get('motor_q'), 'motor q')
    joint = _finite_vector(state.get('joint_q'), 'joint q')
    q = list(motion._current_q)
    for axis in UPPER:
        q[axis] = motor[axis] if _uses_motor_space(axis, motion._kinematic_modes) else joint[axis]
    return q


def plan_segments(motion, request, initial, check):
    """The existing rest-to-rest septic curve, with continuous derivative bounds."""
    q = np.asarray(initial, float)
    limits = request['limits']
    velocity = min(limits['velocity'], motion._max_velocity_rad_s)
    required = request.get('required_start', {})
    if any(abs(q[int(i)]-v) > request['start_tolerance'] for i, v in required.items()):
        raise RecordMotionWarning('먼저 Home → 정면으로 복귀한 뒤 Pre Pick을 실행하세요')
    motion._validate_target(q.tolist())
    plans = []
    for segment in request['segments']:
        goal = q.copy()
        for axis, value in segment['targets'].items():
            goal[int(axis)] = value
        delta = float(np.max(np.abs(goal-q)))
        # Bernstein bounds of the seventh-order rest-to-rest curve: 7, 42, 420.
        duration = max(3., 1.01*7*delta/velocity,
                       1.01*math.sqrt(42*delta/limits['acceleration']),
                       1.01*(420*delta/limits['jerk'])**(1/3))
        steps = math.ceil(duration/.01)
        if sum(p['duration_s'] for p in plans)+steps*.01 > 50:
            raise RecordMotionWarning('recording motion exceeds bounded duration')
        u = np.arange(1, steps+1, dtype=float)/steps
        blend = u**4*(35+u*(-84+u*(70-20*u)))
        poses = q+blend[:, None]*(goal-q)
        poses[-1] = goal
        for index, pose in enumerate(poses):
            if index % 50 == 0:
                check()
            try:
                motion._validate_target(pose.tolist())
                report = motion._safety_call('validate', pose.tolist())
            except (ValueError, SafetyViolation) as exc:
                raise RecordMotionWarning(str(exc)) from exc
            if not motion._safety_report_accepted(report):
                raise RecordMotionWarning(motion._safety_rejection_message(report))
        plans.append(dict(goal=goal, poses=poses, duration_s=steps*.01,
                          arrival_axes=segment['arrival_axes']))
        q = goal
    return plans


def execute_record_motion(motion, command, directory, stopped, report, *, clock=time.monotonic, heartbeat_ok=None):
    """No acquire/release or mode commands: all samples use the caller's Motion."""
    directory = Path(directory)
    request = command['motion']
    output = directory/'record_motions'/command['id']
    output.mkdir(parents=True, exist_ok=False)
    write_packet(output/'request.json', command)
    start = clock()
    first_trace = len(motion.trace)
    result = dict(id=command['id'], lease=command['lease'], at=start, phase='running',
                  init_phase='checking', hardware_executed=False, dds_writes=0,
                  action=request.get('action'), output=str(output),
                  requested_at=command['at'], segments=[], collision_checked=False)

    def progress(phase=None):
        if phase is not None:
            result['init_phase'] = phase
        result.update(at=clock(), dds_writes=len(motion.trace)-first_trace)
        write_packet(directory/'record_motion_status.json', result)

    def check():
        if stopped() or Path(request['stop_file']).exists():
            raise InterruptedError('operator stopped recording motion')
        if heartbeat_ok is not None and not heartbeat_ok():
            raise RecordMotionWarning('GUI heartbeat 지연: 자동 동작 취소, TOW 세션 유지')
        cancellation = read_packet(directory/'record_motion_cancel.json') or {}
        if cancellation.get('id') == command['id'] and cancellation.get('lease') == command['lease']:
            raise RecordMotionWarning(cancellation.get('reason') or 'recording motion cancelled')
        if clock()-start > 60:
            raise RecordMotionWarning('recording motion exceeded 60 seconds')
        lease_dir = Path(command['lease_directory'])
        heartbeat = read_packet(lease_dir/'lease.json')
        if not fresh(heartbeat, clock(), 2.) or heartbeat.get('lease') != command['lease']:
            raise RecordMotionWarning('Record Studio heartbeat lost')
        latest = read_packet(lease_dir/'command.json') or {}
        if latest.get('lease') == command['lease'] and latest.get('action') == 'abort':
            raise InterruptedError('Record Studio cancelled recording motion')
        measured_position(motion, exclusive=True, recording=True)
        return False

    def send(q, *, rebase=False):
        check()
        result['hardware_executed'] = True
        reply = motion.servo({URDF_JOINT_NAMES[i]: float(q[i]) for i in UPPER},
                             duration=.01, interpolation='linear', rebase_from_state=rebase)
        if reply and reply.get('boundary_projected'):
            raise RecordMotionWarning('recording motion projected by Core; sequence cancelled')
        if not np.allclose(np.asarray(motion._current_q)[list(UPPER)], np.asarray(q)[list(UPPER)],
                           atol=1e-8, rtol=0):
            raise RecordMotionWarning('recording motion changed by Core; sequence cancelled')
        result.setdefault('first_publish_returned_at', clock())

    try:
        try:
            validate_request(request)
        except ValueError as exc:
            raise RecordMotionWarning(str(exc)) from exc
        if not fresh(command, clock(), 1.):
            raise RecordMotionWarning('expired recording motion command')
        if not set(UPPER) <= motion._owned_axes or any(motion._kinematic_modes[i] != 1 for i in (0, 3, 4)):
            raise ValueError('recording motion requires owned waist and arms in joint coordinates')
        check()
        initial = measured_position(motion, exclusive=True, recording=True)
        plans = plan_segments(motion, request, initial, check)
        result.update(initial_q=initial, pose_segments=len(plans),
                      preflight_complete_at=clock())
        # Planning is read-only. Capture again immediately before the first command.
        current = measured_position(motion, exclusive=True, recording=True)
        if not np.allclose(np.asarray(current)[list(UPPER)], np.asarray(initial)[list(UPPER)], atol=1e-4, rtol=0):
            initial = current
            plans = plan_segments(motion, request, initial, check)
            result['initial_q'] = initial
        send(initial, rebase=True)
        progress('ready_gains')
        if not enter_ready_gains(motion, check):
            raise InterruptedError('recording motion gain transition cancelled')
        for index, plan in enumerate(plans):
            result['pose_segment'] = index+1
            event = dict(started_at=clock(), duration_s=plan['duration_s'],
                         goal=plan['goal'].tolist(), arrival_axes=plan['arrival_axes'])
            result['segments'].append(event)
            progress('moving')
            report('RECORD_MOTION')
            for step, pose in enumerate(plan['poses']):
                send(pose)
                if step % 10 == 0:
                    progress()
            axes = plan['arrival_axes']
            if axes:
                progress('settling')
                began = clock()
                arrived = None
                while True:
                    check()
                    measured = measured_position(motion, exclusive=True, recording=True)
                    error = max(abs(measured[i]-plan['goal'][i]) for i in axes)
                    if error <= request['start_tolerance']:
                        if arrived is None:
                            arrived = clock()
                        if clock()-arrived >= .25:
                            break
                    else:
                        arrived = None
                    if clock()-began > 5:
                        axis = max(axes, key=lambda i: abs(measured[i]-plan['goal'][i]))
                        raise RecordMotionWarning(f'recording motion measured arrival failed: {error:.5f} rad at '
                                           f'{URDF_JOINT_NAMES[axis]} (axis {axis}): '
                                           f'measured={measured[axis]:.6f}, target={plan["goal"][axis]:.6f}')
                    send(plan['goal'])
                    progress()
            event.update(completed_at=clock(), completion_criterion='measured_arrival' if axes else 'trajectory_complete')
        result.update(phase='completed', completed_at=clock())
        progress('waiting')
        return result
    except BaseException as exc:
        result.update(phase='error', error=f'{type(exc).__name__}: {exc}')
        progress('error')
        raise
    finally:
        result.update(at=clock(), dds_writes=len(motion.trace)-first_trace)
        write_packet(output/'result.json', result)
