"""One torso-frame pose chunk through existing cuRobo planning and guarded SDK transport."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from igris_ik import IKConfig
from igris_ik.constants import UPPER_BODY_SDK_INDICES as OWNED, UPPER_BODY_FIXED_SDK_INDICES as FIXED
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.realtime.robot_control import ArmController, ControlConfig, VENDOR_SOFT_ARM_GAINS, VENDOR_REAL_WAIST_GAINS
from igris_ik.realtime.robot_io import RobotCommandPublisher, RobotStateSubscriber
from igris_ik.realtime.torso_arms import TorsoArmIK
from igris_ik.robot.action_chunk import ActionChunkIK, PoseActionChunk
from igris_ik.robot.trajectory_executor import TrajectoryExecutor
from igris_ik.robot.trajectory_planner import ArmJointTrajectory
from igris_ik.vendor_limits import coupled_halfspaces

WALK_MODE = 'ROBOT_STATE_WALK_LOW'


def require_state(state, namespace, *, now):
    if state is None or state.ns != namespace or state.mode != WALK_MODE:
        raise ValueError('fresh state from the selected namespace in WALK_LOW is required')
    if not 0 <= now - state.t_wall <= .3:
        raise ValueError('robot state is stale or its clock is ahead')
    if state.joint_offsets is not None:
        raise ValueError('simulator joint offsets are forbidden on the real client')
    return state


def execution_trajectory(plan):
    # One-shot playback ends in hold; a moving terminal knot needs a following chunk.
    if np.max(np.abs(plan.dq_sdk[-1, OWNED])) > .02:
        raise ValueError('terminal velocity exceeds 0.02 rad/s; supply a chunk ending at rest')
    count = round(plan.duration_s * 50)
    if count < 1 or not np.isclose(count / 50., plan.duration_s, rtol=0, atol=1e-9):
        raise ValueError('chunk duration must be a multiple of the 20 ms command period')
    q, dq, ddq = plan.sample(np.linspace(0., plan.duration_s, count+1))
    return ArmJointTrajectory(50., q, plan.duration_s,
                              float(np.max(np.abs(dq[:, OWNED]))),
                              float(np.max(np.abs(ddq[:, OWNED]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('chunk', type=Path, help='npz: left/right (K,7) xyz+wxyz, waist_yaw (K,), dt_s scalar, frame="torso"')
    parser.add_argument('--namespace', default='igris_c_IG17')
    parser.add_argument('--state', default='tcp://127.0.0.1:5660')
    parser.add_argument('--cmd', default='tcp://127.0.0.1:5661')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path, default=Path.home() / 'igris_real_logs' / time.strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    with np.load(args.chunk, allow_pickle=False) as data:
        if 'frame' not in data:
            raise ValueError('NPZ must declare frame=torso; old pelvis data needs explicit conversion')
        chunk = PoseActionChunk(data['left'], data['right'], data['waist_yaw'], float(data['dt_s']), str(data['frame'].item()))
    # Same local trajectory-IK configuration as tools/benchmark_action_chunk.py.
    ik = TorsoArmIK(IKConfig(waist_mode='fixed', torso_yaw_only=True,
        control_dt_s=chunk.dt_s, recovery_after_frames=0, local_num_iters=40,
        null_space_weight={**IKConfig().null_space_weight, 'arm': .016}, rest_weight=5/64,
        local_acceleration_weight=.001/64, local_joint_limit_weight=100000.,
        self_collision_cost_margin_m=.001, elbow_out_weight=.05,
        hand_axes_weight=(1, 1, 1, .5, .5, .5)))
    ik.warmup(ik.default_configuration())
    subscriber = RobotStateSubscriber(args.state, recv_timeout_ms=1)
    publisher = None
    executor = TrajectoryExecutor(max_lateness_s=.05)
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(executed=False, namespace=args.namespace, error=None)
    try:
        deadline = time.monotonic() + 5.
        state = None
        while state is None and time.monotonic() < deadline:
            state = subscriber.receive()
        state = require_state(state, args.namespace, now=time.time())
        if np.max(np.abs(state.dq[OWNED])) > .05:
            raise ValueError('start from a stationary upper body (dq <= 0.05 rad/s)')
        if np.max(np.abs(state.q[1:3])) > .01:
            raise ValueError("zero waist roll/pitch before torso-frame chunk execution")
        q_start = state.q.copy(); q_start[1:3] = 0.
        plan = ActionChunkIK(ik).plan(q_start, np.zeros(31), chunk)
        trajectory = execution_trajectory(plan)
        np.savez(args.output / 'planned.npz', q_sdk=plan.q_sdk, dq_sdk=plan.dq_sdk,
                 ddq_sdk=plan.ddq_sdk, dt_s=plan.dt_s, command_q=trajectory.full_q)
        result['plan'] = plan.diagnostics
        if not args.execute:
            print(f'Plan validated; no command publisher created. {args.output}', flush=True)
            return 0
        state = require_state(subscriber.receive(), args.namespace, now=time.time())
        if np.max(np.abs(state.q[OWNED] - trajectory.full_q[0, OWNED])) > .01:
            raise ValueError('robot moved during planning; replan from current state')
        lower, upper = ik.model.full_joint_limits()
        control = ArmController(ControlConfig(slew_rad_s=.5, hold_untracked=False,
            command_waist=True, required_robot_mode=WALK_MODE, arm_gains=VENDOR_SOFT_ARM_GAINS,
            waist_gains=VENDOR_REAL_WAIST_GAINS),
            lower, upper, joint_halfspaces=coupled_halfspaces(list(URDF_JOINT_NAMES)),
            command_guard=ik.full_geometry.command_guard)
        control.arm(state)
        control.follow()
        publisher = RobotCommandPublisher(args.cmd)
        # Give the local PUB/SUB subscription time to connect before the first sample.
        time.sleep(.3)
        last_command = None
        with (args.output / 'execution.jsonl').open('w') as log:
            def submit(q, index):
                nonlocal state, last_command
                started = time.monotonic()
                state = subscriber.receive() or state
                require_state(state, args.namespace, now=time.time())
                # Recheck each command against current leg/neck geometry.
                candidate = q.copy(); candidate[FIXED] = state.q[FIXED]
                checked = ik.check_configuration(candidate, ik.forward(candidate))
                if not checked.feasible:
                    raise ValueError(f'live configuration rejected: {checked.reasons}')
                command = control.tick(time.time(), state, q[15:29], ik_q_waist=q[:3])
                if command is None or control.mode != 'FOLLOWING':
                    raise ValueError(f'control gate: {control.last_trip}')
                if np.max(np.abs(command.q[OWNED] - q[OWNED])) > 1e-6:
                    raise ValueError('slew gate would alter the validated trajectory; hold and replan')
                if time.monotonic()-started > .02:
                    raise ValueError('command validation exceeded 20 ms; hold')
                publisher.send(command)
                last_command = command
                log.write(json.dumps(dict(index=index, t_wall=command.t_wall,
                    q=command.q.tolist(), measured_q=state.q.tolist()))+'\n')
                return True
            try:
                executor.run(trajectory, submit)
            except KeyboardInterrupt:
                result['error'] = 'interrupted; native bridge retains last valid hold'
            result['executor'] = asdict(executor.status())
            result['executed'] = last_command is not None
        if not executor.status().completed:
            raise RuntimeError(result['error'] or executor.status().error or 'execution aborted')
        print('Chunk complete; native bridge retains final hold while WALK_LOW/state remain fresh.', flush=True)
        return 0
    except (ValueError, RuntimeError) as exc:
        result['error'] = str(exc)
        print(f'Refused/stopped: {exc}', flush=True)
        return 2
    finally:
        if publisher is not None:
            publisher.close()
        subscriber.close()
        (args.output / 'result.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    raise SystemExit(main())
