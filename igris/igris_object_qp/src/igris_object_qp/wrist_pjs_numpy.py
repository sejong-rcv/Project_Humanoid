"""Small CPU wrist IK/Jacobian port of WBC wbc_pjs (no Torch/control I/O).

SDK logical order roll,pitch; motor pair Front,Back. Includes the additional
motor/flange four-bar. Geometry validity is NOT polygon or load safety.
Provenance and golden comparison are recorded in docs/tow-load-governor.md.
"""
import numpy as np


def _rotation(q, axis, derivative=False):
    c, s = np.cos(q), np.sin(q)
    if axis == 'x':
        return np.array([[0,0,0],[0,-s,-c],[0,c,-s]]) if derivative else np.array([[1,0,0],[0,c,-s],[0,s,c]])
    return np.array([[-s,0,c],[0,0,0],[-c,0,-s]]) if derivative else np.array([[c,0,s],[0,1,0],[-s,0,c]])


def _rotate(v, q):
    c, s = np.cos(q), np.sin(q)
    return np.stack((c*v[0]-s*v[1], s*v[0]+c*v[1]), axis=-1)


def wrist_motor(side, q):
    """Return motor angles and d(motor)/d(logical), or reject invalid geometry."""
    if side not in ('left', 'right'):
        raise ValueError('unknown wrist side')
    q = np.asarray(q, float)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError('finite roll/pitch pair required')
    sign = 1. if side == 'left' else -1.
    a = np.array([[sign*.004341,.02,.02462],[sign*.004341,-.02,.02462]])
    bar = np.array([[-sign*.031591,0,.005098]]*2)
    local = np.array([[-sign*.0215,.01,-.01],[-sign*.0215,-.01,-.01]])
    rx, ry = _rotation(-q[1],'x'), _rotation(q[0],'y')
    inner = local @ rx.T
    c = inner @ ry.T
    dc = np.stack((inner @ _rotation(q[0],'y',True).T,
                   -(local @ _rotation(-q[1],'x',True).T) @ ry.T), axis=-1)
    d = c-a
    aa = d[:,0]*bar[:,0]+d[:,2]*bar[:,2]
    bb = d[:,0]*bar[:,2]-d[:,2]*bar[:,0]
    radius = np.hypot(aa,bb)
    ratio = (np.sum(d*d,axis=1)+np.sum(bar*bar,axis=1)-.041359183067367279**2)/2/radius
    if not np.isfinite(ratio).all() or np.any(np.abs(ratio)>1):
        raise ValueError('unreachable wrist parallel linkage')
    alpha, phi = np.arccos(ratio), np.arctan2(bb,aa)
    candidates = np.stack((phi+alpha,phi-alpha),axis=1)
    candidates = np.arctan2(np.sin(candidates),np.cos(candidates))
    theta, jac = np.zeros(2), np.zeros((2,2))
    for i in range(2):
        bars = np.array([_rotation(t,'y') @ bar[i] for t in candidates[i]])
        rods = c[i]-a[i]-bars
        cross = bars[:,2]*rods[:,0]-bars[:,0]*rods[:,2]
        branch = np.argmax(cross*(-sign)>=0)
        theta[i] = candidates[i,branch]
        rod = a[i]+bars[branch]-c[i]
        den = rod @ (_rotation(theta[i],'y',True) @ bar[i])
        if abs(den)<=32*np.finfo(float).eps:
            raise ValueError('singular wrist parallel linkage')
        jac[i] = rod @ dc[i]/den
    # Additional four-bar: flange -> motor, physical zero-pose branch.
    motor_zero, flange_zero = 1.5915628019999999, 1.802314271
    av = .03*np.array([np.cos(motor_zero),np.sin(motor_zero)])
    bv = .032*np.array([np.cos(flange_zero),np.sin(flange_zero)])
    fixed = np.array([.130714,0.])
    flange = sign*theta
    t = fixed+_rotate(bv,flange)
    aa = t[:,0]*av[0]+t[:,1]*av[1]
    bb = -t[:,0]*av[1]+t[:,1]*av[0]
    ratio = (np.sum(t*t,axis=1)+av@av-.124**2)/2/np.hypot(aa,bb)
    if not np.isfinite(ratio).all() or np.any(np.abs(ratio)>1):
        raise ValueError('unreachable wrist motor/flange linkage')
    motor = np.arctan2(bb,aa)+np.arccos(ratio)
    motor = np.arctan2(np.sin(motor),np.cos(motor))
    am, bf = _rotate(av,motor), _rotate(bv,flange)
    rod = fixed+bf-am
    num = np.sum(rod*np.stack((-bf[:,1],bf[:,0]),axis=1),axis=1)
    den = np.sum(rod*np.stack((-am[:,1],am[:,0]),axis=1),axis=1)
    if np.any(np.abs(den)<=32*np.finfo(float).eps*.124**2):
        raise ValueError('singular wrist motor/flange linkage')
    jac = (num/den)[:,None]*jac
    if not np.isfinite(jac).all() or np.linalg.cond(jac)>100:
        raise ValueError('ill-conditioned wrist mapping')
    return sign*motor, jac
