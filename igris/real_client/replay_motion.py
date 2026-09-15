"""100 Hz core Motion replay through the existing WALK_LOW bridge.

Without --execute this only checks the offline archive; no sockets are created.
"""
import argparse
import faulthandler
import json
from pathlib import Path
import time
import tomllib

import numpy as np

from igris_core import Motion, JOINT_POSITION_MIN, JOINT_POSITION_MAX
from igris_core.joint_trajectory import JointTrajectory
from igris_ik.realtime.robot_io import RobotCommand, RobotCommandPublisher, RobotState
from igris_ik.robot_geometry import RobotGeometry
from action_chunk import require_state
from replay_q import (OWNED, DEFAULT_GAINS_CONFIG, _start_tolerance,
                      check_joint_limits, joint_limit_constraints, gains)


def load_motion(path):
    with np.load(path,allow_pickle=False) as data:
        if not np.array_equal(data['command_sdk_indices'],OWNED):
            raise ValueError('expected SDK waist + arm indices')
        times=data['motion_knot_t_s']; positions=data['motion_knot_q_rad']
        if positions.shape != (len(times),17):
            raise ValueError('expected (N,17) motion knots')
        full=np.zeros((len(times),31)); full[:,OWNED]=positions
        trajectory=JointTrajectory(times,full)
        trajectory.check_position_limits(JOINT_POSITION_MIN,JOINT_POSITION_MAX,OWNED)
        stamps=data['command_t_s']
        expected=np.arange(round(trajectory.duration_s*100)+1)/100.
        if stamps.shape!=expected.shape or not np.allclose(stamps,expected,atol=1e-9,rtol=0):
            raise ValueError('archive must contain the complete 100 Hz sample grid')
        samples=trajectory.sample(stamps)
        if (data['q_command_rad'].shape!=(len(stamps),17) or
                data['mode'].shape!=stamps.shape or data['trip'].shape!=stamps.shape):
            raise ValueError('archive sample arrays must share the complete timeline')
        if not np.allclose(samples[:,OWNED],data['q_command_rad'],atol=1e-9,rtol=0):
            raise ValueError('motion knots do not reproduce the validated archive')
        if np.any(data['mode']!='FOLLOWING') or np.any(data['trip']!=''):
            raise ValueError('recorded trip or inactive samples')
        check_joint_limits(samples)
        velocity=trajectory.derivative_bound(1,OWNED)
        if velocity>.5+1e-9:
            raise ValueError('motion trajectory exceeds 0.5 rad/s')
        for order,limit in ((2,3.),(3,100.)):
            if trajectory.derivative_bound(order,OWNED)>limit+1e-6:
                raise ValueError(f'motion derivative order {order} exceeds {limit}')
    return trajectory


class ZmqMotionBackend:
    """Motion transport adapter: reuse current state checks and ZMQ schema."""
    def __init__(self,namespace,state_endpoint,command_endpoint,log):
        import zmq
        self.namespace=namespace; self.command_endpoint=command_endpoint; self.log=log
        self.context=zmq.Context(); self.subscriber=self.context.socket(zmq.SUB)
        self.subscriber.setsockopt(zmq.LINGER,0); self.subscriber.setsockopt(zmq.CONFLATE,1)
        self.subscriber.setsockopt(zmq.SUBSCRIBE,b''); self.subscriber.setsockopt(zmq.RCVTIMEO,1)
        self.subscriber.connect(state_endpoint)
        self.publisher=None; self.state=None; self.metadata={}; self.sequence=0

    @staticmethod
    def clock():
        return time.monotonic()

    @staticmethod
    def sleep_until(deadline):
        time.sleep(max(0.,deadline-time.monotonic()))

    def snapshot(self):
        import zmq
        try:
            raw=self.subscriber.recv()
            self.state=RobotState.from_json(raw)
            self.metadata=json.loads(raw)
        except zmq.Again:
            pass
        state=require_state(self.state,self.namespace,now=time.time())
        if self.metadata.get('command_hz') != 100 or self.metadata.get('command_timing') != 'arrival':
            raise ValueError('bridge must be restarted with --command-hz 100 before Motion replay')
        return dict(fresh=True,mode='WALK_LOW',joint_q=state.q.tolist(),joint_dq=state.dq.tolist())

    def wait_for_state(self):
        deadline=time.monotonic()+5.
        while self.state is None and time.monotonic()<deadline:
            try:
                return self.snapshot()
            except ValueError:
                if self.state is not None:
                    raise
        return self.snapshot()

    def acquire(self):
        if self.publisher is not None:
            raise RuntimeError('Motion publisher already active')
        self.publisher=RobotCommandPublisher(self.command_endpoint)
        time.sleep(.3)

    def release(self):
        if self.publisher is not None:
            self.publisher.close(); self.publisher=None

    def publish(self,command):
        message=RobotCommand(self.sequence,time.time(),command['q'],command['dq'],
                             command['kp'],command['kd'],command['kinematic_modes'])
        started=time.monotonic()
        self.publisher.send(message)
        returned=time.monotonic()
        self.log.write(json.dumps(dict(index=self.sequence,t_wall=message.t_wall,
            sent_monotonic=started,send_return_monotonic=returned,q=message.q.tolist(),
            measured_q=self.state.q.tolist()))+'\n')
        self.sequence+=1

    def close(self):
        self.release(); self.subscriber.close(0); self.context.term()


class ReplayGeometry(RobotGeometry):
    def __init__(self):
        super().__init__()
        # Load static URDF/vendor limits once, before arming. Parsing the URDF
        # and checking mesh files on every 10 ms tick causes deadline overruns.
        self.lower, self.upper, a, b = joint_limit_constraints()
        owned_rows = np.any(a[:,OWNED] != 0, axis=1)
        self.a, self.b = a[owned_rows], b[owned_rows]

    def command_guard(self,previous,candidate):
        if (np.any(candidate[OWNED] < self.lower[OWNED]-1e-6) or
                np.any(candidate[OWNED] > self.upper[OWNED]+1e-6) or
                np.any(self.a @ candidate > self.b+1e-6)):
            return 'current URDF/vendor joint limits'
        return super().command_guard(previous,candidate)


def execute_motion(trajectory,namespace,state_endpoint,command_endpoint,output,*,gain_config,
                   approach=False,start_tolerance_rad=.05):
    start_tolerance_rad=_start_tolerance(start_tolerance_rad)
    result=dict(namespace=namespace,rate_hz=100.,error=None)
    motion=None
    with (output/'execution.jsonl').open('w',buffering=1) as log:
        backend=ZmqMotionBackend(namespace,state_endpoint,command_endpoint,log)
        try:
            state=backend.wait_for_state()
            q=np.asarray(state['joint_q']); target=trajectory.sample(0)
            distance=float(np.abs(target[OWNED]-q[OWNED]).max())
            if not approach and distance>start_tolerance_rad:
                raise ValueError('start error exceeds tolerance; use --approach')
            duration=max(1.,1.875*distance/.3,np.sqrt(10/np.sqrt(3)*distance))
            duration=np.ceil(duration*100)/100
            result['approach_duration_s']=float(duration)
            print(f'Motion WALK_LOW: 100 Hz, {trajectory.duration_s:.2f}s replay + {duration:.2f}s approach',flush=True)
            with Motion.walk_low(backend,gains=gain_config,safety=ReplayGeometry()) as motion:
                # Mapping addresses only owned axes; policy-controlled legs stay free.
                from igris_core import URDF_JOINT_NAMES
                motion.servo({URDF_JOINT_NAMES[i]:float(target[i]) for i in OWNED},duration=float(duration))
                reached=np.asarray(backend.snapshot()['joint_q'])
                result['approach_final_error_rad']=float(np.abs(reached[OWNED]-target[OWNED]).max())
                if result['approach_final_error_rad']>start_tolerance_rad:
                    raise ValueError('approach did not reach the recorded start')
                motion.follow_trajectory(trajectory)
        except KeyboardInterrupt:
            result['error']='interrupted; bridge retains last valid hold'
        except (ValueError,RuntimeError) as exc:
            result['error']=str(exc)
        finally:
            result['executed']=backend.sequence>0
            result['executor']=None if motion is None else motion.status
            if result['error'] is not None and motion is not None:
                result['executor']['completed']=False
            if motion is not None:
                (output/'motion_timing.json').write_text(json.dumps(motion.trace)+'\n')
            backend.close()
            (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result['error'] is None and motion is not None and motion.status['completed'] else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--namespace',default='igris_c_IG17')
    parser.add_argument('--state',default='tcp://127.0.0.1:5660')
    parser.add_argument('--cmd',default='tcp://127.0.0.1:5661')
    parser.add_argument('--gains-config',type=Path,default=DEFAULT_GAINS_CONFIG)
    parser.add_argument('--approach',action='store_true')
    parser.add_argument('--start-tolerance-rad',type=_start_tolerance,default=.05)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path,default=Path.home()/'igris_real_logs'/time.strftime('%Y%m%d_%H%M%S_motion'))
    args=parser.parse_args()
    text=args.gains_config.read_text(); config=tomllib.loads(text); kp,kd=gains(config)
    trajectory=load_motion(args.recording)
    print(json.dumps(dict(rate_hz=100.,duration_s=trajectory.duration_s,
        max_velocity_rad_s=trajectory.derivative_bound(1,OWNED),
        kp_sdk17=kp[OWNED].tolist(),kd_sdk17=kd[OWNED].tolist(),hardware_executed=False),indent=2),flush=True)
    if not args.execute:
        print('Motion file checks passed; no robot sockets created.')
        return 0
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'replay_gains.toml').write_text(text)
    with (args.output/'native_fault.log').open('w') as fault_log:
        faulthandler.enable(file=fault_log,all_threads=True)
        try:
            return execute_motion(trajectory,args.namespace,args.state,args.cmd,args.output,gain_config=config,
                approach=args.approach,start_tolerance_rad=args.start_tolerance_rad)
        finally:
            faulthandler.enable()


if __name__=='__main__':
    raise SystemExit(main())
