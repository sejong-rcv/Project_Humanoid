"""Experimental waist-yaw + arms IK with refreshed environment collision costs."""
import time
import numpy as np
import jax
import jax.numpy as jnp
import jaxlie

ACTIVE = np.array([0, *range(15,29)])


def with_active_joints(reference, active):
    result = np.array(reference, dtype=float, copy=True)
    result[ACTIVE] = active
    return result


def paired_box_gaps(a, sizes_a, b, sizes_b):
    ra, rb = a[:,:3,:3], b[:,:3,:3]
    aa, bb = ra.transpose(0,2,1), rb.transpose(0,2,1)
    cross = jnp.cross(aa[:,:,None,:],bb[:,None,:,:]).reshape(-1,9,3)
    axes = jnp.concatenate((aa,bb,cross),axis=1)
    squared = jnp.sum(axes**2,axis=-1)
    # Guard the derivative too: sqrt(0) followed by where still gives NaN.
    axes = axes / jnp.sqrt(jnp.maximum(squared,1e-16))[...,None]
    ar = jnp.sum(jnp.abs(jnp.einsum('nki,nij->nkj',axes,ra))*sizes_a[:,None,:]/2,axis=-1)
    br = jnp.sum(jnp.abs(jnp.einsum('nki,nij->nkj',axes,rb))*sizes_b[:,None,:]/2,axis=-1)
    d = jnp.abs(jnp.einsum('nki,ni->nk',axes,b[:,:3,3]-a[:,:3,3]))-ar-br
    return jnp.max(jnp.where(squared>1e-12,d,-jnp.inf),axis=-1)


class RoomEnvironmentIK:
    """Only 15 decision variables; fixed q is exact, not a weighted preference.

    Near-pair selection is refreshed between bounded optimization rounds. The
    caller must check ALL environment pairs and the resulting path afterwards.
    """
    def __init__(self, ik, reference, root_matrix, local, link_ids, sizes, env, env_sizes):
        self.ik, self.reference = ik, np.array(reference,copy=True)
        self.sizes, self.env, self.env_sizes = sizes, env, env_sizes
        self.active_py = jnp.asarray(ik.mapping.sdk_to_pyroki_indices[ACTIVE])
        base = jnp.asarray(ik.to_pyroki(reference))
        ids, locals_j, root = jnp.asarray(link_ids), jnp.asarray(local), jnp.asarray(root_matrix)
        pair_robot = jnp.repeat(jnp.arange(len(local)),3)
        target_ids = jnp.asarray([ik.robot.links.names.index(n) for n in ('l_hand_root','r_hand_root')])
        def geometry(x):
            cfg = base.at[self.active_py].set(x)
            fk = ik.robot.forward_kinematics(cfg)
            matrices = root @ jaxlie.SE3(fk[ids]).as_matrix() @ locals_j
            return cfg, fk, matrices
        self.geometry = jax.jit(geometry)
        def residual(x, targets, selected):
            cfg, fk, matrices = geometry(x)
            actual = fk[target_ids]
            position = (actual[:,4:]-targets[:,4:]).flatten()*50.
            orientation = (jaxlie.SO3(targets[:,:4]).inverse() @ jaxlie.SO3(actual[:,:4])).log().flatten()*10.
            gaps = paired_box_gaps(matrices[pair_robot],jnp.asarray(sizes)[pair_robot],
                                   jnp.asarray(env)[selected],jnp.asarray(env_sizes)[selected])
            collision = jnp.maximum(.01-gaps,0.)*100.
            self_gap = ik.collision.compute_self_collision_distance(ik.robot,cfg)
            self_cost = jnp.maximum(.01-self_gap,0.)*100.
            rest = (x-jnp.asarray(self.reference[ACTIVE]))*jnp.array([.4]+[.15]*14)
            return jnp.concatenate((position,orientation,collision,self_cost,rest))
        self.residual = jax.jit(residual)
        self.jacobian = jax.jit(jax.jacfwd(residual, argnums=0))

    def solve(self, seed, targets):
        from scipy.optimize import least_squares
        from igris_pyroki.configuration import RobotConfiguration
        from igris_pyroki.result import IKResult, SolverDiagnostics
        from check_room_ik import box_gaps
        started = time.monotonic()
        target = jnp.asarray([[*p.wxyz,*p.position] for p in targets])
        low, high = (v[ACTIVE] for v in self.ik.sdk_limits)
        x = np.clip(np.asarray(seed)[ACTIVE],low+1e-7,high-1e-7)
        self.last_rounds = []
        for round_index in range(3):
            matrices = np.asarray(self.geometry(jnp.asarray(x))[2])
            gaps = box_gaps(matrices,self.sizes,self.env,self.env_sizes)
            selected = jnp.asarray(np.argsort(gaps,axis=1)[:,:3].flatten(),dtype=jnp.int32)
            fun = lambda value: np.asarray(self.residual(jnp.asarray(value),target,selected),dtype=float)
            jac = lambda value: np.asarray(self.jacobian(jnp.asarray(value),target,selected),dtype=float)
            opt = least_squares(fun,x,jac=jac,bounds=(low,high),max_nfev=60,
                                ftol=1e-6,xtol=1e-6,gtol=1e-6)
            x = opt.x
            self.last_rounds.append(dict(round=round_index,nfev=opt.nfev,cost=float(opt.cost),status=int(opt.status)))
        q = with_active_joints(self.reference,x)
        configuration = RobotConfiguration(q)
        hands = self.ik.forward(configuration)
        pe, oe = [], []
        for actual, desired in zip((hands.left,hands.right),targets):
            pe.append(float(np.linalg.norm(actual.position-desired.position)))
            oe.append(float(2*np.arccos(np.clip(abs(actual.wxyz@desired.wxyz),0,1))))
        gap = float(np.min(np.asarray(self.ik.collision.compute_self_collision_distance(self.ik.robot,self.ik.to_pyroki(q)))))
        reasons = []
        if max(pe)>.008: reasons.append('position_residual')
        if max(oe)>.08: reasons.append('orientation_residual')
        if gap<.005: reasons.append('self_collision')
        return IKResult(configuration,not reasons,gap>=.005,tuple(reasons),
                        SolverDiagnostics(time.monotonic()-started,*pe,*oe,gap))
