"""Offline-testable real-arm target composer; no DDS or hardware ownership."""
import numpy as np
from igris_pyroki.object_command import ObjectOperatorCommand
from .tow3_handover import Tow3Handover


class ObjectHandover(Tow3Handover):
    def __init__(self, held_q, qp, velocity=.5):
        super().__init__(held_q, velocity)
        self.qp=qp
        self.mode='TOW3'
        self.pending=False
        self.reason=''

    def request(self, mode):
        if mode not in ('QP','TOW3'):raise ValueError('unknown handover mode')
        if mode=='QP' and self.qp is None:return False
        if not self.enabled:return False
        if mode==self.mode:return True
        self.mode=mode;self.pending=mode=='QP';self.reanchor=True
        if self.qp is not None:self.qp.mode='TOW3'
        return True

    def pause(self):
        super().pause()
        # Re-enter from the held command on resume, never replay operator motion.
        if self.mode=='QP':
            self.pending=True
            if self.qp is not None:self.qp.mode='TOW3'

    def step(self, source, *, fresh, dt=.02, now=0., width_axis=0.):
        if self.mode=='TOW3' or self.qp is None:
            if self.qp is None:self.mode='TOW3';self.pending=False
            return super().step(source,fresh=fresh,dt=dt)
        if not self.enabled or not fresh or source is None:
            if self.mode=='QP':
                self.pending=True
                if self.qp is not None:self.qp.mode='TOW3'
            return super().step(None,fresh=False,dt=dt)
        try:
            raw=np.asarray(source,float)
            if raw.shape!=(31,) or not np.isfinite(raw).all():
                raise ValueError('invalid TOW3 input')
            raw=raw.copy()
            raw[15:29]=np.clip(raw[15:29],self.limits.lower,self.limits.upper)
            raw,_=self.limits.project_wrist_target(raw)
            self.qp.q=self.q.copy()
            result=self.qp.update(ObjectOperatorCommand(raw,True,
                mode_request='OBJECT' if self.pending else None,width_axis=width_axis),now,dt)
            if not result['accepted'] or result['mode']!='QP':
                raise ValueError(result.get('reason','QP rejected'))
            target=np.asarray(result['q'],float)
            self.limits.validate(target)  # Never clip a QP solution after collision checking.
        except (ValueError,TypeError) as exc:
            self.reason=str(exc)
            self.request('TOW3')
            q,status=super().step(source,fresh=fresh,dt=dt)
            return q,'QP_REJECTED_TO_TOW3_'+status
        self.pending=False
        # Existing blend/rate limiter composes only arms; waist and legs stay held.
        q,status=super().step(target,fresh=True,dt=dt)
        return q,'QP_'+status
