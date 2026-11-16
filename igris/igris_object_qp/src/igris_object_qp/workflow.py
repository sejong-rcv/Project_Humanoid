"""Preview-only HOME/READY/TOW3/object-QP workflow. No hardware transport."""
import threading
from queue import SimpleQueue
import numpy as np
from igris_pyroki.object_command import ObjectOperatorCommand


class Workflow:
    def __init__(self, qp, ready, *, review_failed_path=False):
        self.qp=qp
        self.ready=ready
        self.times=np.array([r['t_s'] for r in ready['samples']])
        self.poses=np.array([r['q31'] for r in ready['samples']])
        self.q=np.zeros(31)
        self.qp.q=self.q.copy(); self.qp.raw=self.q.copy()
        self.qp.mode='TOW3'; self.qp.object_pose=None; self.qp.contacts=None
        self.state='HOME'; self.resume_state='HOME'; self.hold_origin='TOW3'
        self.input_hold_origin='TOW3'
        self.offset=np.zeros(14); self.elapsed=0.; self.path=None
        self.tow3_blend_start=None;self.tow3_blend_elapsed=0.
        self.tow3_blend_duration=2.0
        self.reason='Home; C starts READY'
        self.last_qp=self.qp.state()
        self.pending_object=False
        self.ready_error=ready.get('ready_execution_error')
        self.review_failed_path=review_failed_path
        if ready.get('validation',{}).get('sampled_table_check_passed') is False and not review_failed_path:
            self.ready_error='READY rejected: saved path failed table check'
        limits=getattr(qp,'joint_limits',None)
        if limits is not None:
            try:
                for pose in self.poses:limits.validate(pose)
                if np.any(self.poses[:,15:29] < qp.lower-1e-6) or np.any(self.poses[:,15:29] > qp.upper+1e-6):
                    raise ValueError('READY outside QP/model joint bounds')
            except ValueError as exc:
                self.ready_error='READY rejected: '+str(exc)

    def _reset_rates(self):
        self.qp.velocity[:]=0; self.qp.twist[:]=0
        self.qp.width_rate=0.; self.qp.width_reference_rate=0.

    def _anchor(self, source):
        relative=self.qp.mode=='QP' and self.qp.object_pose is not None
        self.offset=(self.q[15:29]-np.asarray(source)[15:29]) if relative else np.zeros(14)
        self.tow3_blend_start=None if relative else self.q[15:29].copy()
        self.tow3_blend_elapsed=0.
        raw=self._input(source)
        self.qp.raw=raw.copy()
        if relative:
            # Keep contacts, width and object pose; reset only the operator reference.
            self.qp.captured_input_ee=self.qp.adapter.hand_poses(raw)[1].copy()
            self.qp.captured_input_object=self.qp.object_pose.copy()
            self.qp.conditioner.reset()
        self._reset_rates()

    def _input(self, source):
        q=np.zeros(31); q[15:29]=np.asarray(source)[15:29]+self.offset
        return q

    def _return_tow3(self, source, reason):
        self.qp.mode='TOW3';self.qp.object_pose=None;self.qp.contacts=None
        self.qp.q=self.q.copy();self.pending_object=False
        self._anchor(source)
        self.state='TOW3';self.reason=reason+'; 2s blend to absolute TOW3'
        self.last_qp=dict(self.qp.state(),q=self.q.copy(),mode='TOW3',accepted=True,reason=self.reason)

    def _tow3_input(self, source, dt):
        # Absolute operator target; temporary blend, never a permanent offset.
        q=np.zeros(31);q[15:29]=np.asarray(source)[15:29]
        if self.tow3_blend_start is not None:
            u=min(self.tow3_blend_elapsed/self.tow3_blend_duration,1.)
            s=u**3*(10+u*(-15+6*u))
            q[15:29]=self.tow3_blend_start+s*(q[15:29]-self.tow3_blend_start)
            self.tow3_blend_elapsed+=dt
            if u>=1.:self.tow3_blend_start=None
        return q

    def action(self, action, source=None):
        # A hardware event carries its original intent, never a delayed toggle.
        a_states={'a_start':('READY',),'a_resume':('PAUSED',),
                  'a_pause':('MOVING_READY','TOW3','QP','ARM_HOLD','INPUT_HOLD')}
        if action in a_states:
            if self.state not in a_states[action]:return
            action='a'
        if action=='ready':
            if self.ready_error is not None:
                self.reason=self.ready_error;return
            if self.state in ('MOVING_READY','PAUSED'):
                self.reason='C ignored during motion/pause'; return
            initial=self.state=='HOME'
            self.linear_ready_path=initial and self.ready.get('interpolation')=='linear'
            self.path=self.poses[:,15:29].copy() if initial else np.stack([self.q[15:29],self.poses[-1,15:29]])
            self.path_times=self.times.copy() if initial else np.array([0.,3.])
            self.elapsed=0.; self.state='MOVING_READY'
            self.pending_object=False
            self.tow3_blend_start=None;self.offset[:]=0.
            self.qp.mode='TOW3';self.qp.object_pose=None;self.qp.contacts=None
            self._reset_rates()
            self.reason='Initial READY path' if initial else 'Return from current arms; path collision NOT validated'
        elif action=='a':
            if self.state=='READY':
                if source is None: self.reason='Fresh TOW3 required'; return
                self._anchor(source);self.state='TOW3';self.reason='TOW3: 2s blend to absolute joints'
            elif self.state=='PAUSED':
                if self.resume_state in ('TOW3','QP','ARM_HOLD'):
                    if source is None:self.reason='Fresh TOW3 required';return
                    self._anchor(source)
                self.state=self.resume_state;self.reason='Resumed'
            elif self.state not in ('HOME',):
                self.resume_state=self.input_hold_origin if self.state=='INPUT_HOLD' else self.state
                self.state='PAUSED';self.pending_object=False;self._reset_rates()
                self.reason='User PAUSE: A required to resume'
        elif action=='b' and self.state in ('TOW3','QP','ARM_HOLD'):
            if self.state=='ARM_HOLD':
                if source is None:self.reason='Fresh TOW3 required';return
                self._anchor(source);self.state=self.hold_origin
                self.reason='TOW3: 2s blend to absolute joints' if self.state=='TOW3' else 'QP reference re-anchored'
            else:
                self.hold_origin=self.state;self.state='ARM_HOLD';self._reset_rates();self.reason='Arms/width held; waist active'
        elif action=='tow3' and self.state in ('QP','TOW3','ARM_HOLD'):
            if source is None:self.reason='Fresh TOW3 required';return
            self._return_tow3(source,'Right B: TOW3 handover')
        elif action=='object' and self.state=='TOW3':
            if source is None:self.reason='Fresh TOW3 required';return
            self.pending_object=True

    def tick(self, source, *, fresh, width_axis=0., waist_axis=0., dt=.01, now=0.):
        dt=min(max(float(dt),0.),.05)
        if self.state=='INPUT_HOLD':
            if fresh and source is not None:
                # TOW3 blends back to absolute input; QP rebases its relative reference.
                # Do not run QP or integrate either stick on the recovery tick.
                self._anchor(source)
                self.state=self.input_hold_origin
                self.reason=('Input recovered: TOW3 absolute blend prepared' if self.qp.mode=='TOW3'
                             else 'Input recovered: QP reference re-anchored')
            return self.q.copy()
        if self.state=='MOVING_READY':
            self.elapsed=min(self.elapsed+dt,float(self.path_times[-1]))
            if len(self.path)==2 and not self.linear_ready_path:
                u=self.elapsed/self.path_times[-1];s=10*u**3-15*u**4+6*u**5
                self.q[15:29]=self.path[0]+s*(self.path[1]-self.path[0])
            else:
                for i in range(14):self.q[15+i]=np.interp(self.elapsed,self.path_times,self.path[:,i])
            if self.elapsed>=self.path_times[-1]:
                self.state='READY';self.reason='READY; A hands over to TOW3'
            self.qp.q[15:29]=self.q[15:29]
        elif self.state=='READY':
            # READY holds arms, not the independent waist joystick. Stale
            # input holds locally without changing the A handover semantics.
            if fresh and source is not None:
                self.reason='READY; arms held, waist active; A hands over to TOW3'
                self._step_waist(waist_axis,dt)
        elif self.state in ('TOW3','QP','ARM_HOLD'):
            if not fresh or source is None:
                self.input_hold_origin=self.state;self.state='INPUT_HOLD'
                self.pending_object=False;self._reset_rates()
                self.reason='TOW3 gap: temporary INPUT_HOLD; resumes automatically when fresh'
                return self.q.copy()
            if self.state!='ARM_HOLD':
                entering_object=self.pending_object
                if entering_object:
                    # Capture actual held contacts and the unblended operator EE.
                    # The controller's OBJECT entry does not apply raw joints.
                    self.tow3_blend_start=None
                input_q=(self._tow3_input(source,dt) if self.state=='TOW3' and not entering_object
                         else self._input(source))
                command=ObjectOperatorCommand(input_q,True,
                    mode_request='OBJECT' if getattr(self,'pending_object',False) else None,width_axis=width_axis)
                self.pending_object=False
                # Only arm q goes into the fixed-base QP; waist is composed below.
                self.qp.q[15:29]=self.q[15:29]
                result=self.qp.update(command,now,dt)
                self.last_qp=result
                if not result['accepted']:
                    self._return_tow3(source,'QP rejected: '+result['reason'])
                    return self.q.copy()
                projector=getattr(getattr(self.qp,'joint_limits',None),'project_wrist_target',None)
                if result['mode']=='TOW3' and projector is not None:
                    result['q'],result['tow3_wrist_projection']=projector(result['q'])
                    self.qp.q[15:29]=result['q'][15:29]
                self.q[15:29]=result['q'][15:29]
                self.state='QP' if result['mode']=='QP' else 'TOW3'
                self.reason=result['reason']
                if self.state=='TOW3':
                    self.reason=(f'TOW3 absolute blend {min(self.tow3_blend_elapsed/self.tow3_blend_duration,1.):.0%}'
                                 if self.tow3_blend_start is not None else 'TOW3 absolute joint tracking')
                    if result.get('tow3_wrist_projection',{}).get('applied'):
                        self.reason+=' | wrist PJS input corrected'
            self._step_waist(waist_axis,dt)
        return self.q.copy()

    def _step_waist(self,axis,dt):
        candidate=self.q.copy();candidate[0]=np.clip(self.q[0]+.4*np.clip(axis,-1,1)*dt,-np.pi,np.pi)
        self.q=candidate


class AButtonGate:
    """50 ms stable press; rearm only after 100 ms continuous release."""
    def __init__(self):
        self.reset(0,True)

    def reset(self,stamp,pressed):
        self.armed=False;self.release_since=None if pressed else stamp
        self.press_since=None;self.pending=None

    def update(self,pressed,stamp,action,immediate=False):
        if not pressed:
            self.press_since=None;self.pending=None
            if self.release_since is None:self.release_since=stamp
            if stamp-self.release_since>=100_000_000:self.armed=True
            return None
        self.release_since=None
        if not self.armed:return None
        if self.press_since is None:
            self.press_since=stamp;self.pending=action
            self.delay_ns=0 if immediate else 50_000_000
        if stamp-self.press_since>=self.delay_ns:
            result=self.pending
            self.armed=False;self.press_since=None;self.pending=None
            return result
        return None


class WorkflowButtons:
    """Capture every input edge at DDS ingress, not at the GUI update rate."""
    def __init__(self, *, allow_object_entry=True):
        self.previous=None;self.received_ns=None;self.c_indices={0}
        self.learn_side=None;self.last_learning='READY: left C buttons[0]; right C: app start/pause/resume'
        self.a_gates={4:AButtonGate()}
        if allow_object_entry:self.a_gates[6]=AButtonGate()

    def consume(self,sample,state='HOME'):
        prev=self.previous
        contiguous=self.received_ns is not None and 0<(sample.received_ns-self.received_ns)/1e9<.5
        if self.received_ns is not None and sample.received_ns<=self.received_ns:return []
        self.previous=sample.buttons;self.received_ns=sample.received_ns
        if not contiguous or prev is None:
            for i,gate in self.a_gates.items():gate.reset(sample.received_ns,bool(sample.buttons[i]))
            return []
        rising=[i for i in range(8) if sample.buttons[i] and not prev[i]]
        if self.learn_side:
            for i,gate in self.a_gates.items():gate.reset(sample.received_ns,bool(sample.buttons[i]))
            if self.learn_side != 'left':
                self.learn_side=None;self.last_learning='Right C controls app start/pause/resume; no READY binding'
                return []
            valid=(0,3)
            if len(rising)==1 and rising[0] in valid:
                self.c_indices.add(rising[0]);self.last_learning=f'{self.learn_side} C = buttons[{rising[0]}]';self.learn_side=None
            return []
        active=state in ('MOVING_READY','TOW3','QP','ARM_HOLD','INPUT_HOLD')
        intent='a_pause' if active else 'a_resume' if state=='PAUSED' else 'a_start' if state=='READY' else None
        a=self.a_gates[4].update(bool(sample.buttons[4]),sample.received_ns,intent,immediate=active)
        right=(self.a_gates[6].update(bool(sample.buttons[6]),sample.received_ns,
                                     'object' if state=='TOW3' else None)
               if 6 in self.a_gates else None)
        mapping={1:'b',5:'tow3',**{i:'ready' for i in self.c_indices}}
        events=list(dict.fromkeys(mapping[i] for i in rising if i in mapping))
        return ([a] if a else [])+events+([right] if right else [])


class WorkflowInput:
    """DDS mailbox: never call GUI, QP or pause logic while holding its lock."""
    def __init__(self, *, allow_object_entry=True):
        self.lock=threading.Lock()
        self.decoder=WorkflowButtons(allow_object_entry=allow_object_entry)
        self.actions=SimpleQueue()
        self.latest=None
        self.received=0
        self.state='HOME'
        self.real_buttons=None

    def receive(self,sample):
        if self.real_buttons is not None:self.real_buttons.consume(sample)
        with self.lock:
            self.latest=sample
            self.received+=1
            for action in self.decoder.consume(sample,state=self.state):
                self.actions.put((action,sample.received_ns))

    def snapshot(self):
        with self.lock:
            return self.latest,self.received,self.decoder.last_learning

    def set_state(self,state):
        with self.lock:self.state=state

    def learn(self,side):
        with self.lock:
            self.decoder.learn_side=side
            self.decoder.last_learning=f'Waiting for {side} C'
