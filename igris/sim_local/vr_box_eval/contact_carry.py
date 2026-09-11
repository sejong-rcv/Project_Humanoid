"""Contact-driven box task; inputs are observed vendor physics and IK acknowledgements."""
import numpy as np

PALM_SEAT_LIMIT = 4.0  # Virtual angular preload up to 10.6 degrees; measured contact stops it.
PALM_GEOMETRY_ARC = 2.0  # Initial placement checks the unloaded 5.3-degree surface arc.


class ContactCarry:
    def __init__(self, mass, friction=.8):
        if not np.isfinite([mass,friction]).all() or mass<=0 or friction<=0:
            raise ValueError('mass and friction must be finite and positive')
        self.required_force = 1.5 * mass * 9.81 / (2 * friction)
        self.preload_force = max(1., self.required_force)
        self.contact_threshold_N = min(.5, .1*mass*9.81)
        self.surface_force_N = max(.1,self.contact_threshold_N)
        self.phase = 'approach'
        self.value = np.array([0., -.02, 0., -np.pi/4, 0., 0.])  # clock, preload, lift, yaw, left/right seating
        self.proposal = self.value.copy()
        self.force = np.zeros(2)
        self.patch = np.zeros(4)  # left bump/MCP plate, right bump/MCP plate; tips are auxiliary
        self.stable = self.phase_age = self.probe_settled = 0.
        self.step_scale = 1.
        self.ceiling = .035
        self.retry_delay = 0.
        self.reason = None
        self.rejections = 0
        self.events = []

    def acknowledge(self, proposal, accepted, *, progressing=False):
        if accepted:
            self.value = np.array(proposal, copy=True)
            self.step_scale = min(1., self.step_scale*1.1)
        else:
            self.rejections += 1
            if progressing:
                return  # MoveL is still approaching the endpoint; this is not an IK rejection.
            self.step_scale = max(.01, self.step_scale*.5)
            self.retry_delay = .15

    def transition(self, phase):
        self.events.append(dict(phase=phase,preload_m=float(self.value[1]),lift_m=float(self.value[2])))
        self.phase = phase
        self.phase_age = self.stable = 0.

    def restore_surface_contact(self, q, step):
        if np.min(self.force)<self.preload_force:
            q[1]=min(self.ceiling,q[1]+.002*step)
        for side in range(2):
            palm,pad=self.patch[2*side:2*side+2]
            if palm<self.surface_force_N and self.force[side]>=self.preload_force:
                q[4+side]=max(0.,q[4+side]-.5*step)
            elif pad<self.surface_force_N<=palm:
                q[4+side]=min(PALM_SEAT_LIMIT,q[4+side]+.5*step)

    def update(self, dt, *, fresh, forces, patches, box_lift, supported):
        dt = min(max(float(dt),0.),.05)
        self.phase_age += dt
        if not fresh:
            self.stable = 0.
            self.proposal = self.value.copy()
            return self.proposal
        blend = 1-np.exp(-dt/.15)
        self.force += blend*(np.asarray(forces)-self.force)
        self.patch += blend*(np.asarray(patches)-self.patch)
        palm_force = float(np.min(self.patch[[0,2]]))
        seated = bool(np.min(self.patch)>=self.surface_force_N and
                      np.min(self.patch.reshape(2,2).sum(1))>=self.preload_force)
        secure = palm_force>=self.preload_force if self.phase in ('approach','squeeze') else seated
        self.stable = self.stable+dt if secure else 0.
        q = self.value.copy();step = 0. if self.retry_delay>0 else 2*dt*self.step_scale
        self.retry_delay = max(0.,self.retry_delay-dt)
        if self.phase == 'approach':
            q[0] = min(19., q[0]+step)
            if self.value[0]>=19.:self.transition('squeeze')
        elif self.phase == 'squeeze':
            # Stop preload at sufficient palm force; fingertips are supplementary.
            if self.stable>=.3:
                self.transition('seat_palm')
            elif not secure:
                q[1] = min(self.ceiling, q[1]+.004*step)
            if self.phase_age>35.:
                self.reason='insufficient_contact_within_ik_range';self.transition('failed')
        elif self.phase == 'seat_palm':
            # Restore palm pressure before tilting; preload still requires IK acknowledgement.
            if self.stable>=.3:
                self.transition('probe_lift')
            else:
                self.restore_surface_contact(q,step)
            if self.phase_age>20.:
                self.reason='broad_palm_not_seated';self.transition('failed')
        elif self.phase == 'probe_lift':
            if seated:
                q[2] = min(.04,q[2]+.01*step)
            else:
                self.restore_surface_contact(q,step)
            self.probe_settled = self.probe_settled+dt if self.value[2]>=.04-1e-6 else 0.
            if box_lift>.012 and not supported and self.stable>=.3:
                self.transition('lift')
            elif self.probe_settled>2. or self.phase_age>16.:
                self.reason='probe_lift_not_secure';self.transition('failed')
        elif self.phase in ('lift','carry_left'):
            if box_lift<.005:
                self.reason='contact_lost';self.transition('failed')
            elif not seated:
                # Hold lift/yaw; missing broad contact needs seating, not more palm force.
                self.restore_surface_contact(q,step)
            elif self.phase=='lift':
                q[2]=min(.08,q[2]+.02*step)
                if self.value[2]>=.08:self.transition('carry_left')
            else:
                q[3]=min(np.pi/4,q[3]+np.pi/24*step)
                if self.value[3]>=np.pi/4:self.transition('lower')
        elif self.phase == 'lower':
            q[2]=max(0.,q[2]-.02*step)
            if supported and self.value[2]<=.002:self.transition('open')
        elif self.phase == 'open':
            q[1]=max(-.02,q[1]-.012*step)
            if self.value[1]<=-.02 and np.max(self.force)<self.contact_threshold_N:self.transition('done')
        if self.phase in ('failed','done'):
            q=self.value.copy()
        self.proposal=q
        return q.copy()
