"""SIM-only torque experiment. Native SDK messages, emulated services.

The offline runner does not initialize DDS. State comes from mj_step, never
from trajectory qpos assignment. Rendering is a separate measured-state replay.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .dds import URDF_NAMES
from .startup import Startup, Feedback, Phase


class SimServiceError(RuntimeError):
    pass


def quintic(start, end, elapsed, duration):
    if duration <= 0:
        raise ValueError('Positive blend duration required')
    u = np.clip(elapsed / duration, 0., 1.)
    s = 10*u**3-15*u**4+6*u**5
    ds = (30*u**2-60*u**3+30*u**4)/duration if 0 < u < 1 else 0.
    return start+s*(end-start), ds*(end-start)


class Plant:
    def __init__(self, manifest, sdk):
        self.sdk=sdk
        self.model=mujoco.MjModel.from_xml_path(manifest['scene'])
        self.data=mujoco.MjData(self.model)
        self.home=np.array(manifest['home_q'])
        self.qadr=np.array([self.model.joint(n).qposadr[0] for n in URDF_NAMES])
        self.vadr=np.array([self.model.joint(n).dofadr[0] for n in URDF_NAMES])
        self.act=np.array([self.model.actuator(n).id for n in URDF_NAMES])
        self.limits=self.model.actuator_ctrlrange[self.act].copy()
        self.ranges=np.array(manifest['joint_limit_ranges'])
        self.data.qpos[self.qadr]=self.home
        self.data.qpos[self.qadr[22]]-=.04  # One initial condition, not motion execution.
        mujoco.mj_forward(self.model,self.data)
        self.kp=np.array([50,25,25,500,200,50,500,50,50,500,200,50,500,50,50,
                         50,50,30,30,15,15,15,50,50,30,30,15,15,15,2,5],float)
        self.kd=np.array([.8,.8,.8,3,.5,.5,3,3,3,3,.5,.5,3,3,3,
                         .5,.5,.15,.15,.1,.1,.1,.5,.5,.15,.15,.1,.1,.1,.05,.1])
        self.mode='ROBOT_STATE_NOT_READY'
        self.torque=False
        self.hold=self.q.copy()
        self.home_started=None
        self.home_start_q=None
        self.active_at=None
        self.pending=[]
        self.applied=None
        self.step_count=0
        self.received_lowcmd=0
        self.rejected_lowcmd=0
        self.max_tau_ratio=0.
        self.min_joint_margin=1e9
        self.tau=np.zeros(31)
        self.last_command=self.q.copy()
        self.services=[]

    @property
    def q(self): return self.data.qpos[self.qadr].copy()
    @property
    def dq(self): return self.data.qvel[self.vadr].copy()
    @property
    def now(self): return float(self.data.time)

    def call(self, action):
        self.services.append(dict(time_s=self.now,action=action,backend='SIM_SERVICE_EMULATOR'))
        if action=='TORQUE_ON':
            self.torque=True;self.hold=self.q;self.mode='ROBOT_STATE_IDLE'
        elif action=='HIGH_LEVEL' and self.torque and self.mode=='ROBOT_STATE_IDLE':
            self.mode='ROBOT_STATE_HIGH_MOTION_STANDBY'
        elif action=='HOME' and self.mode=='ROBOT_STATE_HIGH_MOTION_STANDBY':
            self.home_started=self.now;self.home_start_q=self.q
            self.mode='ROBOT_STATE_HIGH_MOTION_ACTIVE'
        elif action=='LOW_LEVEL' and self.mode=='ROBOT_STATE_HIGH_MOTION_STANDBY':
            self.hold=self.q;self.mode='ROBOT_STATE_LOW'
        else:
            raise SimServiceError(f'Invalid simulator transition {self.mode} -> {action}')
        return {'success':True,'backend':'SIM_SERVICE_EMULATOR'}

    def consume_lowcmd(self, message):
        if self.mode!='ROBOT_STATE_LOW':
            self.rejected_lowcmd+=1
            raise SimServiceError('LowCmd before LOW mode')
        if any(int(v)!=int(self.sdk.KinematicMode.PJS) for v in message.kinematic_modes()):
            raise SimServiceError('Expected PJS for all five groups')
        motors=message.motors()
        frame=tuple(np.array([getattr(m,key)() for m in motors]) for key in ('q','dq','tau','kp','kd'))
        if not all(v.shape==(31,) and np.isfinite(v).all() for v in frame):
            raise SimServiceError('Invalid LowCmd')
        # Same 10 physics-step command delay as igris_mit_sim/sim_server.py.
        self.pending.append((self.step_count+10,frame))
        self.received_lowcmd+=1

    def feedback(self):
        # Exercise the native LowState layout before feeding the same startup gate.
        msg=self.sdk.LowState();states=[]
        for q,dq,tau in zip(self.q,self.dq,self.tau):
            j=self.sdk.JointState();j.q(float(q));j.dq(float(dq));j.tau_est(float(tau));states.append(j)
        msg.joint_state(states)
        return Feedback(self.now,self.now,tuple(j.q() for j in msg.joint_state()),
                        tuple(j.dq() for j in msg.joint_state()),self.mode,'ROBOT_ENV_SIM',self.active_at)

    def step(self):
        for _ in range(7):  # 300 Hz command, 2100 Hz plant time.
            while self.pending and self.pending[0][0]<=self.step_count:
                _,self.applied=self.pending.pop(0)
            target,velocity=self.hold,np.zeros(31)
            kp,kd,ff=self.kp,self.kd,np.zeros(31)
            if self.mode=='ROBOT_STATE_HIGH_MOTION_ACTIVE':
                self.active_at=self.now
                target,velocity=quintic(self.home_start_q,self.home,self.now-self.home_started,2.)
                if self.now-self.home_started>2. and np.max(np.abs(self.q-self.home))<.005 and np.max(np.abs(self.dq))<.01:
                    self.mode='ROBOT_STATE_HIGH_MOTION_STANDBY';self.hold=self.home.copy()
            elif self.mode=='ROBOT_STATE_LOW' and self.applied is not None:
                target,velocity,ff,kp,kd=self.applied
            self.last_command=target.copy()
            tau=ff+kp*(target-self.q)+kd*(velocity-self.dq)+self.data.qfrc_bias[self.vadr]
            if not self.torque:tau[:]=0.
            self.max_tau_ratio=max(self.max_tau_ratio,float(np.max(np.abs(tau)/self.limits[:,1])))
            self.tau=np.clip(tau,self.limits[:,0],self.limits[:,1])
            self.data.ctrl[self.act]=self.tau
            mujoco.mj_step(self.model,self.data)
            self.min_joint_margin=min(self.min_joint_margin,float(np.min(np.minimum(self.q-self.ranges[:,0],self.ranges[:,1]-self.q))))
            self.step_count+=1


def make_command(sdk,q,dq,kp,kd):
    msg=sdk.LowCmd();msg.kinematic_modes([sdk.KinematicMode.PJS]*5)
    motors=[]
    for i in range(31):
        m=sdk.MotorCmd();m.id(i);m.q(float(q[i]));m.dq(float(dq[i]));m.tau(0.)
        m.kp(float(kp[i]));m.kd(float(kd[i]));motors.append(m)
    msg.motors(motors)
    return msg


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args()
    import igris_c_sdk as sdk
    assert not sdk.ChannelFactory.Instance().IsInitialized()
    manifest=json.loads(args.manifest.read_text());out=args.manifest.parent
    if manifest['selected'] is None:
        raise SystemExit('No CAD-clear path selected. Run blocked before simulation motion.')
    plant=Plant(manifest,sdk)
    startup=Startup(plant,None,clock=lambda:plant.now,expected_environment='ROBOT_ENV_SIM')
    startup.begin(plant.feedback())
    rows=[]; stage='STARTUP'; stage_start=None; start_q=None
    target=np.array(manifest['selected']['q_sdk'])
    endpoints=[];fault=None; max_tracking=0.
    while plant.now<35.:
        try:
            if stage=='STARTUP':
                startup.tick(plant.feedback())
                if startup.phase==Phase.LOW_CONFIRMED:
                    stage='MOVE_TO_BOARD';stage_start=plant.now;start_q=plant.q
            if stage!='STARTUP':
                startup.require_low_level(plant.feedback())
                elapsed=plant.now-stage_start
                goal=target if stage in ('MOVE_TO_BOARD','CAPTURE_HOLD') else plant.home
                q,dq=quintic(start_q,goal,elapsed,6.)
                if stage in ('CAPTURE_HOLD','HOME_HOLD'):q,dq=goal,np.zeros(31)
                msg=make_command(sdk,q,dq,plant.kp,plant.kd)
                plant.consume_lowcmd(msg)
                tracking=float(np.max(np.abs(plant.q-plant.last_command)))
                max_tracking=max(max_tracking,tracking)
                if tracking>.05:raise SimServiceError(f'tracking_error {tracking:.6f} rad')
                if stage.startswith('MOVE') and elapsed>=6.:
                    stage='CAPTURE_HOLD' if stage=='MOVE_TO_BOARD' else 'HOME_HOLD';stage_start=plant.now
                elif stage.endswith('HOLD') and elapsed>=2.:
                    error=float(np.max(np.abs(plant.q-goal)))
                    speed=float(np.max(np.abs(plant.dq)))
                    endpoints.append(dict(stage=stage,time_s=plant.now,max_error_rad=error,max_speed_rad_s=speed))
                    if error>.01 or speed>.02:raise SimServiceError('Endpoint did not settle')
                    if stage=='HOME_HOLD':break
                    stage='MOVE_HOME';stage_start=plant.now;start_q=plant.q
            rows.append(np.r_[plant.now,plant.q,plant.dq,plant.last_command,plant.tau])
            plant.step()
        except Exception as exc:
            fault=str(exc);break
    if not endpoints or endpoints[-1]['stage']!='HOME_HOLD':
        fault=fault or 'Simulation timeout before return HOME'
    trace=np.array(rows)
    np.savez_compressed(out/'motion_trace.npz',trace=trace,joint_names=np.array(URDF_NAMES))
    report=dict(kind='MUJOCO_TORQUE_SIMULATION',passed=fault is None and plant.max_tau_ratio<1. and plant.min_joint_margin>0.,
                fault=fault,simulation_seconds=plant.now,physics_steps=plant.step_count,
                physics_hz=2100,command_hz_in_sim_time=300,lowcmd_messages_consumed=plant.received_lowcmd,
                max_tracking_error_rad=max_tracking,max_requested_torque_fraction=plant.max_tau_ratio,
                min_joint_limit_margin_rad=plant.min_joint_margin,endpoints=endpoints,
                startup_events=startup.events,services=plant.services,selected=manifest['selected']['id'],
                dds_initialized=False,service_backend='SIM_SERVICE_EMULATOR_NOT_VENDOR_IMPLEMENTATION',
                transport='IN_PROCESS_NATIVE_SDK_MESSAGES',hardware_commands_sent=0,
                qpos_assignment='INITIAL_CONDITION_ONLY; motion from mj_step',
                assumptions=manifest['model_limitations']+['Exact model qfrc_bias compensation assumed',
                    'Simulation HOME is repository default_pose.json; actual HOME remains unverified'],
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    (out/'simulation_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('startup_events','assumptions')},indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
