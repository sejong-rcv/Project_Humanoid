"""Integrated arm modes and bounded waist target generation, without transport."""
import numpy as np
from igris_core import JOINT_POSITION_MIN, JOINT_POSITION_MAX
from .object_handover import ObjectHandover


class IntegratedHandover(ObjectHandover):
    def __init__(self, held_q, qp, ready_q, velocity=.5, *, allow_waist=True):
        super().__init__(held_q,qp,velocity)
        self.ready_q=np.asarray(ready_q,float).copy()
        self.limits.validate(self.ready_q)
        self.arm_hold=False;self.returning=False;self.at_ready=False
        self.allow_waist=bool(allow_waist)

    def enable(self):
        super().enable()
        self.at_ready=False

    def action(self, action):
        if action=='arm_hold_on':
            self.arm_hold=True;self.reanchor=True
            if self.mode=='QP':
                self.pending=True
                if self.qp is not None:self.qp.mode='TOW3'
            return
        if action=='tow3_reconnect':
            self.arm_hold=False;self.returning=False;self.at_ready=False
            self.request('TOW3');self.reanchor=True
            return
        if action in ('enable','pause'):
            if action=='enable':
                self.enable();self.at_ready=False
            else:self.pause()
        elif not self.enabled:return
        elif action=='ready':
            self.returning=True;self.arm_hold=False;self.at_ready=False
            self.mode='TOW3'
            if self.qp is not None:self.qp.mode='TOW3'
            self.reanchor=True
        elif action=='arm_hold':
            self.arm_hold=not self.arm_hold;self.reanchor=True
            if self.mode=='QP':
                self.pending=True
                if self.qp is not None:self.qp.mode='TOW3'
        elif action in ('qp','tow3'):
            if self.returning:return
            self.at_ready=False;self.request('QP' if action=='qp' else 'TOW3')

    def step(self, source, *, fresh, dt=.02, now=0., width_axis=0., waist_axis=0.):
        if not np.isfinite(dt) or not 0<dt<=.05:raise ValueError('invalid control interval')
        self.input_event=None
        if not self.enabled:return self.q.copy(),'PAUSED'
        if not fresh:
            self.reanchor=True
            if self.mode=='QP':
                self.pending=True
                if self.qp is not None:self.qp.mode='TOW3'
            return self.q.copy(),'INPUT_HOLD'
        returning_this_tick=self.returning
        if self.arm_hold or self.at_ready:
            status='ARM_HOLD' if self.arm_hold else 'READY'
        elif self.returning:
            from .tow3_handover import Tow3Handover
            _,status=Tow3Handover.step(self,self.ready_q,fresh=True,dt=dt)
            status='RETURNING_READY'
            if np.max(abs(self.q[15:29]-self.ready_q[15:29]))<1e-6:
                self.returning=False;self.at_ready=True;status='READY'
        else:
            _,status=super().step(source,fresh=fresh,dt=dt,now=now,width_axis=width_axis)
        # TOW3 owns PJS waist roll/pitch targets. Its waist yaw is deliberately
        # ignored; yaw remains independently integrated from the joystick.
        if self.allow_waist and not returning_this_tick and status not in (
                'RETURNING_READY','INPUT_REJECTED','INPUT_HOLD','PAUSED'):
            try:
                waist=np.asarray(source,float)
                if waist.shape==(31,) and np.isfinite(waist[1:3]).all():
                    self.q[1:3]=waist[1:3]
            except (TypeError,ValueError):
                pass
        axis=float(waist_axis)
        if not np.isfinite(axis):axis=0.
        axis=0. if abs(axis)<.05 else np.clip(axis,-1.,1.)
        # Keep entry roll/pitch unchanged; integrate joystick yaw only.
        if self.allow_waist and not self.returning and status not in ('RETURNING_READY','INPUT_REJECTED','INPUT_HOLD'):
            rate=min(.4,self.velocity/1.875)
            self.q[0]=np.clip(self.q[0]+rate*axis*dt,JOINT_POSITION_MIN[0],JOINT_POSITION_MAX[0])
        return self.q.copy(),status
