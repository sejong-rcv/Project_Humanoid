"""Arms-only absolute TOW3 handover; pure target generation, no transport."""
import numpy as np
from .core_limits import CoreArmLimits


class Tow3Handover:
    def __init__(self, held_q, velocity=.5):
        self.q=np.asarray(held_q,float).copy()
        if self.q.shape!=(31,) or not np.isfinite(self.q).all():
            raise ValueError('31 finite held coordinates required')
        if not np.isfinite(velocity) or velocity<=0:raise ValueError('invalid velocity')
        self.velocity=velocity;self.limits=CoreArmLimits()
        self.enabled=False;self.reanchor=True;self.elapsed=0.;self.origin=self.q[15:29].copy()
        self.input_event=None

    def enable(self):
        self.enabled=True;self.reanchor=True

    def pause(self):
        self.enabled=False;self.reanchor=True

    def _bounded_arm_delta(self, delta, dt):
        alpha=min(1.,self.velocity*dt/1.875/max(float(np.max(np.abs(delta))),1e-12))
        return alpha*delta

    def _condition_target(self, source):
        source=np.asarray(source,float)
        if source.shape!=(31,) or not np.isfinite(source).all():
            raise ValueError('invalid TOW3 input: expected 31 finite values')
        target=self.q.copy()
        target[15:29]=np.clip(source[15:29],self.limits.lower,self.limits.upper)
        target,_=self.limits.project_wrist_target(target)
        self.limits.validate(target)
        return source,target

    def step(self, source, *, fresh, dt=.02):
        self.input_event=None
        if not np.isfinite(dt) or not 0<dt<=.05:raise ValueError('invalid control interval')
        if not self.enabled:return self.q.copy(),'PAUSED'
        if not fresh or source is None:
            self.reanchor=True
            return self.q.copy(),'INPUT_HOLD'
        try:
            # Condition the external target before blending. Core limits remain strict.
            source,target=self._condition_target(source)
        except (ValueError, TypeError) as exc:
            self.input_event=dict(kind='rejected',reason=str(exc))
            self.reanchor=True
            return self.q.copy(),'INPUT_REJECTED'
        changed=np.flatnonzero(np.abs(target[15:29]-source[15:29])>1e-9)+15
        if len(changed):
            self.input_event=dict(kind='projected',axes=changed.tolist(),
                raw_rad=source[changed].tolist(),target_rad=target[changed].tolist())
        if self.reanchor:
            self.origin=self.q[15:29].copy();self.elapsed=0.;self.reanchor=False
        u=min(self.elapsed/2.,1.);s=u**3*(10+u*(-15+6*u))
        desired=self.origin+s*(target[15:29]-self.origin)
        delta=desired-self.q[15:29]
        candidate=self.q.copy();candidate[15:29]+=self._bounded_arm_delta(delta,dt)
        self.limits.validate(candidate)
        self.q=candidate;self.elapsed+=dt
        return self.q.copy(), 'BLENDING' if u<1 else 'TRACKING'
