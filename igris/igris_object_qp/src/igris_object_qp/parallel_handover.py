"""Experimental command-space palm-parallel transition; no transport ownership.

HAND ROOT +X is the palm normal. Opposed normals define parallel palm planes;
finger twist is free. This is a kinematic constraint, not a grasp-force model.
"""
from functools import lru_cache
import os

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, minimize

from .core_limits import CoreArmLimits
from .tow3_continuous import Tow3ContinuousHandover

WRISTS = np.array([19, 20, 21, 26, 27, 28])
ADJUSTABLE = np.array([15, 16, 17, 19, 20, 21, 22, 23, 24, 26, 27, 28])
PARALLEL_TOLERANCE_RAD = np.radians(.25)


def experiment_enabled():
    return os.environ.get('IGRIS_TEST_PARALLEL_HANDOVER') == '1'


@lru_cache(maxsize=1)
def kinematics():
    import jax
    jax.config.update('jax_enable_x64', True)
    from igris_pyroki.bimanual_movel_pyroki import BimanualMoveLPyroki
    kin = BimanualMoveLPyroki()
    kin.warmup(np.zeros(31))
    return kin


def warmup_experiment():
    if experiment_enabled():
        kinematics()  # Compile before entering the existing Core motion owner.


def palm_normals(hands):
    from igris_pyroki._rigid import rotate_vector
    return np.array([rotate_vector(hand[:4], [1., 0., 0.]) for hand in hands])


def parallel_error(hands):
    left, right = palm_normals(hands)
    return float(np.arctan2(np.linalg.norm(np.cross(left, -right)), left @ -right))


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def project_parallel_pose(q, kin, limits=None, *, maximum_change_rad=np.pi / 2):
    """Keep elbows fixed and palm heights within 1 mm; shoulders change at most 5 deg."""
    from igris_pyroki._rigid import rotate_vector
    limits = limits or CoreArmLimits()
    q = limits._vector(q).copy()
    limits.validate(q)
    if not np.isfinite(maximum_change_rad) or maximum_change_rad <= 0:
        raise ValueError('positive finite wrist adjustment bound required')
    normals = palm_normals(kin.hand_poses(q))
    direction = normals[0] - normals[1]
    if np.linalg.norm(direction) < 1e-6:
        raise ValueError('parallel target ambiguous: palms point in the same direction')
    direction /= np.linalg.norm(direction)
    tangent = np.linalg.svd(direction[None, :])[2][1:]
    axes = ADJUSTABLE
    wrist = np.isin(axes, WRISTS)
    start = q[axes].copy()
    bounds = np.where(wrist, maximum_change_rad, min(maximum_change_rad, np.radians(5.)))
    weights = np.where(wrist, 1., 10.)  # Prefer wrists while allowing small height corrections.

    def heights(hands):
        return np.array([h[6]+rotate_vector(h[:4], [0., 0., .125])[2] for h in hands])

    initial_heights = heights(kin.hand_poses(q))

    def candidate(values):
        result = q.copy()
        result[axes] = values
        return result

    def equality(wrists):
        return tangent @ palm_normals(kin.hand_poses(candidate(wrists))).sum(axis=0)

    def jacobian(wrists):
        linear = kin.linearize(candidate(wrists))
        normals = palm_normals(linear.hands_wxyz_xyz)
        return sum(tangent @ -_skew(n) @ j[3:, axes-15]
                   for n, j in zip(normals, (linear.left_jacobian, linear.right_jacobian)))

    def height_jacobian(wrists):
        linear = kin.linearize(candidate(wrists))
        return np.array([(j[:3]-_skew(rotate_vector(h[:4], [0., 0., .125])) @ j[3:])[2, axes-15]
                         for h, j in zip(linear.hands_wxyz_xyz,
                                         (linear.left_jacobian, linear.right_jacobian))])

    matrix = limits.matrix[:, axes-15]
    offset = limits.matrix @ q[15:29] - matrix @ start
    result = minimize(
        lambda x: .5 * np.sum(weights*(x-start)**2), start, jac=lambda x: weights*(x-start),
        method='SLSQP',
        bounds=Bounds(np.maximum(limits.lower[axes-15], start-bounds),
                      np.minimum(limits.upper[axes-15], start+bounds)),
        constraints=[dict(type='eq', fun=equality, jac=jacobian),
                     NonlinearConstraint(lambda x: heights(kin.hand_poses(candidate(x)))-initial_heights,
                                         -.001, .001, jac=height_jacobian),
                     LinearConstraint(matrix, -np.inf, limits.bound-offset-1e-8)],
        options=dict(maxiter=100, ftol=1e-12))
    target = candidate(result.x)
    final = palm_normals(kin.hand_poses(target))
    if (not result.success or np.max(np.abs(equality(result.x))) > 1e-7
            or np.max(np.abs(heights(kin.hand_poses(target))-initial_heights)) > .001+1e-8
            or final[0] @ direction <= 0. or final[1] @ -direction <= 0.
            or parallel_error(kin.hand_poses(target)) > 1e-6):
        raise ValueError('no feasible palm-parallel target: ' + result.message)
    limits.validate(target)
    return target


class ParallelPalmQP:
    """Closest bounded joint velocity with a hard relative-normal equality."""
    period = .01

    def __init__(self, kin, limits, tracking_limits):
        self.kin, self.limits = kin, limits
        self.vmax = tracking_limits.velocity.ravel()
        self.amax = self.vmax / tracking_limits.ramp_seconds
        self.velocity = np.zeros(14)
        self.diagnostics = None

    def step(self, current, desired):
        current = self.limits._vector(current).copy()
        desired = self.limits._vector(desired)
        self.limits.validate(current)
        self.limits.validate(desired)
        linear = self.kin.linearize(current)
        left, right = palm_normals(linear.hands_wxyz_xyz)
        if parallel_error(linear.hands_wxyz_xyz) > PARALLEL_TOLERANCE_RAD:
            raise ValueError('parallel transition requires an aligned start command')
        tangent = np.linalg.svd(left[None, :])[2][1:]
        equality = tangent @ (linear.left_jacobian[3:] - linear.right_jacobian[3:])
        target = 8. * tangent @ np.cross(left, -right)
        dt = self.period
        lower = np.maximum.reduce([-self.vmax, self.velocity-self.amax*dt,
                                   (self.limits.lower-current[15:29])/dt])
        upper = np.minimum.reduce([self.vmax, self.velocity+self.amax*dt,
                                   (self.limits.upper-current[15:29])/dt])
        requested = self.velocity + dt * np.clip(
            12.**2 * (desired[15:29]-current[15:29]) - 24.*self.velocity,
            -self.amax, self.amax)
        wrist = self.limits.velocity_constraint(current, dt)
        if np.any(lower > upper):
            raise ValueError('parallel QP position/acceleration bounds infeasible')
        result = minimize(
            lambda v: .5*np.sum((v-requested)**2), np.clip(self.velocity, lower, upper),
            jac=lambda v: v-requested, method='SLSQP', bounds=Bounds(lower, upper),
            constraints=[LinearConstraint(equality, target, target),
                         LinearConstraint(wrist.matrix, wrist.lower, wrist.upper)],
            options=dict(maxiter=80, ftol=1e-12))
        v = result.x
        residual = float(np.max(np.abs(equality @ v-target)))
        if (not result.success or not np.isfinite(v).all() or residual > 1e-7
                or np.any(v < lower-1e-8) or np.any(v > upper+1e-8)
                or np.any(wrist.matrix @ v > wrist.upper+1e-8)):
            raise ValueError('parallel QP rejected: ' + result.message)
        candidate = current.copy()
        candidate[15:29] += dt*v
        self.limits.validate(candidate)
        error = parallel_error(self.kin.hand_poses(candidate))
        if error > PARALLEL_TOLERANCE_RAD:
            raise ValueError('parallel QP failed nonlinear FK check')
        self.velocity = v.copy()
        self.diagnostics = dict(parallel_error_deg=float(np.degrees(error)),
                                equality_residual=residual, iterations=int(result.nit),
                                minimum_proxy_clearance_m=float(np.min(linear.distances)))
        return candidate


class ParallelPalmHandover(Tow3ContinuousHandover):
    """Post Grasp entry only; subsequent ordinary TOW tracking stays unchanged."""
    def __init__(self, *args, kin=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.parallel = ParallelPalmQP(kin or kinematics(), self.limits, self.tracker.limits)
        self.parallel_active = False
        self.parallel_pending = True
        self.raw_entry_target = None

    def _bounded_arm_delta(self, delta, dt):
        if self.parallel_active:
            return delta  # QP bounds the issued samples; do not filter the reference twice.
        return super()._bounded_arm_delta(delta, dt)

    def enable(self, source=None):
        super().enable(source)
        self.parallel.velocity[:] = 0.
        self.parallel_active = self.parallel_pending
        if self.parallel_active:
            try:
                if parallel_error(self.parallel.kin.hand_poses(self.q)) > PARALLEL_TOLERANCE_RAD:
                    raise ValueError('Post Grasp start command is not palm-parallel')
                if self.entry_target is not None:
                    self.raw_entry_target = self.entry_target.copy()
                    self.entry_target = project_parallel_pose(self.entry_target, self.parallel.kin, self.limits)
            except Exception:
                self.entry_target = None
                self.enabled = self.parallel_active = False
                raise

    def acknowledge(self, applied_q):
        super().acknowledge(applied_q)
        self.parallel.velocity[:] = 0.

    def acknowledge_load(self, applied_q):
        super().acknowledge_load(applied_q)
        self.parallel.velocity[:] = 0.

    def step(self, source, **kwargs):
        start = self.q.copy()
        if self.returning or self.at_ready or self.mode != 'TOW3':
            self.parallel_pending = self.parallel_active = False
        if (self.parallel_pending and self.enabled and not self.arm_hold and self.reanchor
                and self.entry_target is None and kwargs.get('fresh')):
            try:
                self._condition_target(source)
            except (ValueError, TypeError):
                pass
            else:
                self.enable(source)
        if (self.parallel_active and self.entry_target is not None and self.elapsed >= 2.
                and np.max(np.abs(start[15:29]-self.entry_target[15:29])) < 1e-5
                and np.max(np.abs(self.parallel.velocity)) < 1e-4):
            self.entry_target = None
            self.parallel_pending = self.parallel_active = False
        target, status = super().step(source, **kwargs)
        if not self.parallel_active:
            return target, status
        if status in ('INPUT_HOLD', 'INPUT_REJECTED'):
            self.parallel.velocity[:] = 0.
            return target, status
        if self.entry_target is None:
            self.parallel_active = False
            return target, status
        samples = []
        try:
            for fraction in (.5, 1.):
                q = self.parallel.step(start if not samples else samples[-1], target)
                q[:3] = start[:3] + fraction*(target[:3]-start[:3])
                samples.append(q)
        except Exception:
            self.acknowledge(start)
            self.parallel_active = False
            raise  # Never fall back to the unconstrained proposal on rejection.
        self.q = samples[-1].copy()
        self.tracker.reset(self.q)
        self.stream_samples = np.asarray(samples)
        return self.q.copy(), 'PARALLEL_BLEND'
