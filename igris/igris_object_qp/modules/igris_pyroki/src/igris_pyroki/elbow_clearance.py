"""Low-priority outward elbow motion, activated by arm/torso proximity."""
import jax
import jax.numpy as jnp
import numpy as np


def unit_direction_jacobian(vector, jacobian):
    length=float(np.linalg.norm(vector))
    if length<1e-6:
        raise ValueError('degenerate shoulder-to-elbow direction')
    direction=np.asarray(vector)/length
    return direction,(np.eye(3)-np.outer(direction,direction))@jacobian/length


def spread_direction_task(vectors, jacobians, degrees):
    """Signed upper-arm lateral inclination, not a shoulder joint angle."""
    if not np.isfinite(degrees) or not 0<=degrees<=60:
        raise ValueError('spread angle must be between 0 and 60 degrees')
    rows=[];rates=[];angles=[]
    for vector,jac,side in zip(vectors,jacobians,(1.,-1.),strict=True):
        direction,derivative=unit_direction_jacobian(vector,jac)
        lateral=side*direction[1]
        rows.append(side*derivative[1])
        rates.append(float(np.clip(2.*(np.sin(np.radians(degrees))-lateral),-.30,.30)))
        angles.append(float(np.degrees(np.arcsin(np.clip(lateral,-1,1)))))
    return np.asarray(rows),np.asarray(rates),angles


class ElbowClearance:
    def __init__(self, adapter):
        self.adapter=adapter
        names=tuple(adapter.ik.robot.links.names)
        indices=jnp.array([names.index('l_elbow_bracket'),names.index('r_elbow_bracket')])
        shoulders=jnp.array([names.index('l_shoulder_frame'),names.index('r_shoulder_frame')])
        arms=jnp.asarray(adapter._arm_indices)
        def values(template,q):
            poses=adapter.ik.robot.forward_kinematics(template.at[arms].set(q))
            return jnp.stack((poses[indices,4:],poses[indices,4:]-poses[shoulders,4:]))
        self._linearize=jax.jit(lambda t,q:(values(t,q),jax.jacfwd(values,argnums=1)(t,q)))
        self.activation=np.zeros(2)
        self.mode='outward'
        self.mirror_rate=np.zeros(3)
        self.spread_rate=np.zeros(2)
        self.spread_deg=20.
        self.masks=[]
        for side in ('l_','r_'):
            self.masks.append(np.array([
                (':torso' in label) and any(side+name in label for name in
                    ('upper_arm','elbow','forearm','shoulder'))
                for label in adapter.pair_labels]))
        self.diagnostics={}

    def task(self,q,lin,dt):
        template=self.adapter.to_pyroki(q)
        values,derivatives=self._linearize(jnp.asarray(template),jnp.asarray(template[self.adapter._arm_indices]))
        points,jac=np.asarray(values)[0],np.asarray(derivatives)[0]
        # QP uses frozen zero-waist torso axes: left is +Y, right is -Y.
        distances=np.array([np.min(lin.distances[m]) if m.any() else np.inf for m in self.masks])
        # Smoothly activate within 10 cm; full bias below 3 cm, no inward pull.
        target=np.clip((.10-distances)/.07,0.,1.)
        target=target*target*(3.-2.*target)
        self.activation+=(1.-np.exp(-dt/.25))*(target-self.activation)
        rows=np.zeros((2,20))
        rows[:,:14]=np.array(jac)[:,1,:]*np.array([1.,-1.])[:,None]
        rate=.04*self.activation
        self.diagnostics=dict(distance_m=[None if not np.isfinite(d) else float(d) for d in distances],
            activation=self.activation.tolist(),elbow_y_m=np.asarray(points)[:,1].tolist(),
            requested_outward_m_s=rate.tolist())
        if self.mode=='spread':
            joint_rows,requested,angles=spread_direction_task(np.asarray(values)[1],
                np.asarray(derivatives)[1],self.spread_deg)
            self.spread_rate+=(1.-np.exp(-dt/.25))*(requested-self.spread_rate)
            rows=np.zeros((2,20));rows[:,:14]=joint_rows
            self.diagnostics.pop('requested_outward_m_s',None)
            self.diagnostics.update(mode='spread',target_deg=float(self.spread_deg),
                actual_deg_left_right=angles,requested_lateral_rate=self.spread_rate.tolist())
            return 3.*rows,3.*self.spread_rate
        if self.mode=='mirror':
            # Right solved arm is a frozen reference for this tick, not another
            # variable to pull toward the left arm. QP torso/waist is fixed.
            vectors=np.asarray(values)[1]
            left,left_jac=unit_direction_jacobian(vectors[0],np.asarray(derivatives)[1,0])
            right,_=unit_direction_jacobian(vectors[1],np.asarray(derivatives)[1,1])
            target=right*np.array([1.,-1.,1.])
            requested=2.*(target-left)
            requested*=min(1.,.30/max(np.linalg.norm(requested),1e-12))
            self.mirror_rate+=(1.-np.exp(-dt/.25))*(requested-self.mirror_rate)
            rows=np.zeros((3,20));rows[:,:14]=left_jac
            rows[:,7:14]=0.  # never recruit right-arm redundancy for mirroring
            self.diagnostics.pop('requested_outward_m_s',None)
            self.diagnostics.update(mode='mirror',reference='current solved right arm',
                requested_direction_rate=self.mirror_rate.tolist(),
                direction_error_deg=float(np.degrees(np.arccos(np.clip(left@target,-1.,1.)))),
                left_direction=left.tolist(),target_direction=target.tolist())
            return 3.*rows,3.*self.mirror_rate
        self.diagnostics['mode']='outward'
        return 3.*rows,3.*rate
