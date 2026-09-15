"""Recorded cmd_q -> existing native SDK bridge at 50 Hz; no IK or mode services."""
import argparse
from dataclasses import asdict
import faulthandler
import json
import platform
from pathlib import Path
import time
import tomllib

import numpy as np

from action_chunk import require_state
from igris_ik.assets import validate_urdf
from igris_core import UPPER_BODY_INDICES, URDF_JOINT_NAMES, upper_body_gains
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.robot_io import RobotCommand, RobotCommandPublisher, RobotStateSubscriber
from igris_ik.robot.trajectory_executor import TrajectoryExecutor
from igris_ik.robot.trajectory_planner import ArmJointTrajectory
from igris_ik.robot.trajectory import _quintic
from igris_ik.robot_geometry import RobotGeometry
from igris_ik.vendor_limits import coupled_halfspaces

DEFAULT_GAINS_CONFIG = Path(__file__).with_name('replay_gains.toml')
OWNED = np.asarray(UPPER_BODY_INDICES, dtype=int)


def load_replay(path):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data['command_sdk_indices'], OWNED):
            raise ValueError('expected waist 0..2 + arms 15..28 in SDK order')
        q, t = data['q_command_rad'], data['command_t_s']
        mode, trip = data['mode'], data['trip']
        if (q.ndim != 2 or q.shape != (len(t), 17) or t.ndim != 1 or
                mode.shape != t.shape or trip.shape != t.shape or len(t) < 2 or
                not np.isfinite(q).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
            raise ValueError('invalid command shape, finite values, or timestamps')
        active = np.flatnonzero(mode == 'FOLLOWING')
        if len(active) < 2 or np.any(np.diff(active) != 1) or np.any(trip != ''):
            raise ValueError('requires a continuous FOLLOWING recording without a recorded trip')
        # Never replay the initial DISARMED zeros; retain the recorded entry motion.
        q, t = q[active], t[active]-t[active[0]]
    stamps = np.arange(int(np.ceil(t[-1]*50))+1)/50
    full = np.zeros((len(stamps), 31))
    full[:, OWNED] = np.column_stack([np.interp(stamps, t, q[:, i]) for i in range(17)])
    check_joint_limits(full)
    velocity = np.diff(full, axis=0)*50
    if np.max(np.abs(velocity)) > .501:
        raise ValueError('recorded command exceeds 0.5 rad/s (1 mrad/s rounding tolerance)')
    if np.max(np.abs(velocity[-1])) > .02:
        raise ValueError('recording must end at rest before final hold')
    plan = ArmJointTrajectory(50., full, stamps[-1], float(np.max(np.abs(velocity))),
                             float(np.max(np.abs(np.diff(velocity, axis=0)*50))) if len(velocity)>1 else 0.)
    return plan


def joint_limit_constraints():
    bounds = validate_urdf().joint_limits
    lower, upper = np.array([bounds[n] for n in URDF_JOINT_NAMES]).T.copy()
    for i, name in enumerate(URDF_JOINT_NAMES[:3]):
        limits = np.deg2rad(IKConfig().waist_limits_deg[name])
        lower[i], upper[i] = max(lower[i], limits[0]), min(upper[i], limits[1])
    a, b = coupled_halfspaces(list(URDF_JOINT_NAMES))
    return lower, upper, a, b


def check_joint_limits(full):
    lower, upper, a, b = joint_limit_constraints()
    if (np.any(full[:, OWNED] < lower[OWNED]-1e-6) or
            np.any(full[:, OWNED] > upper[OWNED]+1e-6) or np.any(full @ a.T > b+1e-6)):
        raise ValueError('command exceeds current URDF/vendor joint limits')


def approach_frames(start, target, geometry):
    distance = float(np.max(np.abs(target[OWNED]-start[OWNED])))
    # Quintic derivative maxima: 1.875 and 10/sqrt(3). Approach only: 0.3 rad/s, 1 rad/s².
    duration = max(1., 1.875*distance/.3, np.sqrt(10/np.sqrt(3)*distance))
    intervals = int(np.ceil(duration*50))
    frames = np.tile(start, (intervals+1, 1))
    frames[:, OWNED] += _quintic(np.linspace(0., 1., intervals+1))[:, None]*(target[OWNED]-start[OWNED])
    check_joint_limits(frames)
    # The quintic follows the straight joint segment; sample that full segment before publishing.
    reason = geometry.command_guard(frames[0], frames[-1])
    if reason:
        raise ValueError(f'approach rejected before publishing: {reason}')
    return frames


def gains(config=None):
    return upper_body_gains(DEFAULT_GAINS_CONFIG if config is None else config, command_waist=True)


def _start_tolerance(value):
    value = float(value)
    if not np.isfinite(value) or not 0 < value <= .1:
        raise ValueError('start tolerance must be > 0 and <= 0.1 rad (bridge first-command limit)')
    return value


def execute(plan, namespace, state_endpoint, command_endpoint, output, *, approach=False, start_tolerance_rad=.05,
            gain_config=None):
    start_tolerance_rad = _start_tolerance(start_tolerance_rad)
    kp, kd = gains(gain_config)
    geometry = RobotGeometry()
    subscriber = RobotStateSubscriber(state_endpoint, recv_timeout_ms=1)
    publisher = None
    executor = TrajectoryExecutor(max_lateness_s=.05)
    result = dict(executed=False, namespace=namespace, error=None,
                  runtime=dict(python=platform.python_version(), libc=platform.libc_ver(), numpy=np.__version__),
                  approach_requested=approach, start_tolerance_rad=start_tolerance_rad,
                  collision_buffer_per_sphere_m=geometry.buffer_m,
                  collision_pair_clearance_m=2*geometry.buffer_m)
    validation_times = []
    result.update(kp_sdk17=kp[OWNED].tolist(), kd_sdk17=kd[OWNED].tolist())
    try:
        deadline = time.monotonic()+5.
        state = None
        while state is None and time.monotonic() < deadline:
            state = subscriber.receive()
        state = require_state(state, namespace, now=time.time())
        error = np.abs(state.q[OWNED]-plan.full_q[0, OWNED])
        speed = np.abs(state.dq[OWNED])
        result['start_check'] = dict(max_error_rad=float(error.max()),
            error_joint=URDF_JOINT_NAMES[OWNED[error.argmax()]], max_speed_rad_s=float(speed.max()),
            speed_joint=URDF_JOINT_NAMES[OWNED[speed.argmax()]])
        if speed.max() > .05:
            raise ValueError(f'stationary upper body required: {result["start_check"]["speed_joint"]} '
                             f'|dq|={speed.max():.4f} rad/s > 0.05 rad/s')
        if not approach and error.max() > start_tolerance_rad:
            raise ValueError(f'start error at {result["start_check"]["error_joint"]}: {error.max():.4f} rad '
                             f'> {start_tolerance_rad:.4f} rad; use --approach for a distant start')
        start_q = state.q.copy()
        entry = approach_frames(start_q, plan.full_q[0], geometry)
        entry[:, np.setdiff1d(np.arange(31), OWNED)] = 0.
        full = np.vstack((entry[:-1], plan.full_q))
        execution = ArmJointTrajectory(50., full, (len(full)-1)/50,
                                       plan.max_joint_velocity_rad_s, plan.max_joint_acceleration_rad_s2)
        result['approach_duration_s'] = (len(entry)-1)/50
        print(f'namespace={namespace}, WALK_LOW fresh; 50 Hz, {execution.duration_s:.2f}s '
              f'including {result["approach_duration_s"]:.2f}s approach', flush=True)
        publisher = RobotCommandPublisher(command_endpoint)
        time.sleep(.3)  # allow the local PUB/SUB subscription to connect
        state = require_state(subscriber.receive(), namespace, now=time.time())
        if np.max(np.abs(state.q[OWNED]-start_q[OWNED])) > .01:
            raise ValueError('robot moved during approach validation; restart from current state')
        previous = state.q.copy()
        replay_started = False
        with (output/'execution.jsonl').open('w', buffering=1) as log:
            def submit(q, index):
                nonlocal state, previous, replay_started
                started = time.monotonic()
                cpu_started = time.thread_time()
                timing = dict(index=index)
                result['last_validation'] = timing
                state = require_state(subscriber.receive() or state, namespace, now=time.time())
                received = time.monotonic()
                timing['state_receive_ms'] = (received-started)*1000
                if not replay_started and index >= len(entry)-1:
                    errors = np.abs(state.q[OWNED]-plan.full_q[0, OWNED])
                    reached_error = float(errors.max())
                    joint = URDF_JOINT_NAMES[OWNED[errors.argmax()]]
                    result['approach_final_error_rad'] = reached_error
                    result['approach_final_error_joint'] = joint
                    if reached_error > start_tolerance_rad:
                        raise ValueError(f'approach did not reach the recorded start: {joint} error '
                                         f'{reached_error:.6f} rad ({np.rad2deg(reached_error):.3f} deg) '
                                         f'> {start_tolerance_rad:.6f} rad tolerance')
                    replay_started = True
                if np.max(np.abs(previous[OWNED]-state.q[OWNED])) > .5:
                    raise ValueError('tracking_error > 0.5 rad')
                if np.max(np.abs(q[OWNED]-previous[OWNED])) > .031:
                    raise ValueError('command step exceeds three 50 Hz intervals')
                start, candidate = state.q.copy(), state.q.copy()
                start[OWNED], candidate[OWNED] = previous[OWNED], q[OWNED]
                guard_started = time.monotonic()
                timing['state_checks_ms'] = (guard_started-received)*1000
                reason = geometry.command_guard(start, candidate)
                finished = time.monotonic()
                timing.update(collision_ms=(finished-guard_started)*1000,
                              validation_ms=(finished-started)*1000,
                              validation_thread_ms=(time.thread_time()-cpu_started)*1000)
                validation_times.append(timing)
                if reason or finished-started > .02:
                    result['rejected_sample'] = dict(timing=timing, previous_q=start.tolist(),
                                                    candidate_q=candidate.tolist(), measured_q=state.q.tolist())
                if reason:
                    raise ValueError(reason)
                if finished-started > .02:
                    raise ValueError(f'command validation exceeded 20 ms: {timing["validation_ms"]:.2f} ms '
                                     f'(collision {timing["collision_ms"]:.2f} ms, '
                                     f'state receive {timing["state_receive_ms"]:.2f} ms)')
                command = RobotCommand(index, time.time(), q, np.zeros(31), kp, kd, np.ones(5, dtype=int))
                publisher.send(command)
                previous = candidate
                result['executed'] = True
                log.write(json.dumps(dict(index=index, t_wall=command.t_wall, q=command.q.tolist(),
                                          measured_q=state.q.tolist(), timing=timing))+'\n')
                return True
            executor.run(execution, submit)
        if not executor.status().completed:
            raise RuntimeError(executor.status().error or 'execution aborted')
    except KeyboardInterrupt:
        result['error'] = 'interrupted; native bridge retains last valid hold'
    except (ValueError, RuntimeError) as exc:
        result['error'] = str(exc)
    finally:
        result['executor'] = asdict(executor.status())
        if publisher is not None:
            publisher.close()
        subscriber.close()
        if validation_times:
            result['validation_timing_ms'] = dict(samples=len(validation_times))
            for key in ('state_receive_ms', 'state_checks_ms', 'collision_ms', 'validation_ms', 'validation_thread_ms'):
                values = [sample[key] for sample in validation_times]
                result['validation_timing_ms'][key] = dict(mean=float(np.mean(values)),
                    p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)), max=float(np.max(values)))
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result['executor']['completed'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--namespace', default='igris_c_IG17')
    parser.add_argument('--state', default='tcp://127.0.0.1:5660')
    parser.add_argument('--cmd', default='tcp://127.0.0.1:5661')
    parser.add_argument('--execute', action='store_true', help='send commands; default checks the file without robot I/O')
    parser.add_argument('--approach', action='store_true', help='validate and move from current stationary pose to the recorded start at <=0.3 rad/s')
    parser.add_argument('--gains-config', type=Path, default=DEFAULT_GAINS_CONFIG,
                        help='TOML [motion.gains.<joint>] values; loaded before execution, never reloaded during motion')
    parser.add_argument('--start-tolerance-rad', type=_start_tolerance, default=.05,
                        help='measured start/approach endpoint tolerance (default 0.05, maximum 0.1 rad); does not alter q or gains')
    parser.add_argument('--output', type=Path, default=Path.home()/'igris_real_logs'/time.strftime('%Y%m%d_%H%M%S_replay_q'))
    args = parser.parse_args()
    gain_text = args.gains_config.read_text()
    gain_config = tomllib.loads(gain_text)
    kp, kd = gains(gain_config)
    plan = load_replay(args.recording)
    print(json.dumps(dict(rate_hz=50., samples=len(plan.full_q), duration_s=plan.duration_s,
        runtime=dict(python=platform.python_version(), libc=platform.libc_ver(), numpy=np.__version__),
        max_velocity_rad_s=plan.max_joint_velocity_rad_s,
        max_acceleration_rad_s2=plan.max_joint_acceleration_rad_s2,
        first_q_sdk17=plan.full_q[0, OWNED].tolist(),
        command_sdk_indices=OWNED.tolist(), kp_sdk17=kp[OWNED].tolist(), kd_sdk17=kd[OWNED].tolist(),
        gains_config=str(args.gains_config.resolve()), start_tolerance_rad=args.start_tolerance_rad,
        hardware_executed=False), indent=2), flush=True)
    if not args.execute:
        print('File checks passed; no robot sockets created. Collision/start checks run on execution.')
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'replay_gains.toml').write_text(gain_text)
    # SIGFPE/SIGSEGV bypass Python exceptions and finally blocks. Keep this file
    # open throughout execution so a native crash still leaves its Python stack.
    with (args.output/'native_fault.log').open('w') as fault_log:
        faulthandler.enable(file=fault_log, all_threads=True)
        try:
            return execute(plan, args.namespace, args.state, args.cmd, args.output, approach=args.approach,
                           start_tolerance_rad=args.start_tolerance_rad, gain_config=gain_config)
        finally:
            faulthandler.enable()  # reset to stderr before closing fault_log


if __name__ == '__main__':
    raise SystemExit(main())
