"""Torso-relative 14-DoF differential IK via ProxQP, without an IK library.

`step` integrates one velocity-limited QP tick; `solve` repeats ticks offline.
Only arm entries 15:29 of the SDK q are changed. No hardware API is imported.
"""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import proxsuite
from scipy.spatial.transform import Rotation

from igris.hl_ik.common import ARM_NAMES, EE_NAMES, SDK_NAMES, OUTPUT
from igris.hl_ik.geometry import coupled_halfspaces
from .collision import CapsuleGeometry, load_capsule_model


@dataclass
class QPResult:
    q: np.ndarray
    accepted: bool
    converged: bool
    reason: str
    position_error_m: float
    orientation_error_rad: float
    min_distance_m: float
    elapsed_ms: float
    qp_ms: float
    iterations: int
    active_collision_rows: int
    backtracks: int
    qp_restarts: int = 0


class TorsoQPIK:
    def __init__(self, model_path=None, *, mode='weighted', collision=True,
                 clearance=.005, activation_distance=.08, velocity_limit=1.5):
        if mode not in ('weighted', 'hierarchical'):
            raise ValueError('mode must be weighted or hierarchical')
        if not (np.isfinite([clearance, activation_distance, velocity_limit]).all()
                and 0 < clearance < activation_distance and velocity_limit > 0):
            raise ValueError('require 0 < clearance < activation and positive velocity limit')
        self.model_path = Path(model_path or OUTPUT/'model/igris_c_rcv_hand_torso.xml').resolve()
        self.model, proxies = load_capsule_model(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.geometry = CapsuleGeometry(self.model, proxies)
        self.mode, self.collision = mode, collision
        self.clearance, self.activation_distance = clearance, activation_distance
        self.velocity_limit = velocity_limit
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in ARM_NAMES])
        self.dadr = np.array([self.model.joint(n).dofadr[0] for n in ARM_NAMES])
        self.sdk_qadr = np.array([self.model.joint(n).qposadr[0] for n in SDK_NAMES[:29]])
        self.limits = self.model.jnt_range[[self.model.joint(n).id for n in ARM_NAMES]].copy()
        self.A, self.b = coupled_halfspaces(list(ARM_NAMES))
        self.ee_ids = [self.model.body(n).id for n in EE_NAMES]
        self._qps = {}  # Fixed dimensions retain ProxQP's previous iterate.
        self.qp_cold_restarts = 0
        self.set_q(np.zeros(31))

    def set_q(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (31,) or not np.isfinite(q).all():
            raise ValueError('expected finite SDK q[31] in radians')
        if np.any(np.abs(q[29:]) > 1e-10):
            raise ValueError('this model has neck joints fixed at zero')
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.sdk_qadr] = q[:29]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def kinematics(self, q):
        self.set_q(q)
        poses, jacs = [], []
        for body in self.ee_ids:
            rotation = self.data.xmat[body].reshape(3, 3)
            poses.append(np.r_[self.data.xpos[body], Rotation.from_matrix(rotation).as_quat(scalar_first=True)])
            jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, self.data, jp, jr, body)
            jacs.append(np.vstack([jp, jr])[:, self.dadr])
        return np.array(poses), np.vstack(jacs)

    @staticmethod
    def _targets(targets):
        targets = np.asarray(targets, dtype=float)
        if (targets.shape != (2, 7) or not np.isfinite(targets).all()
                or np.any(np.linalg.norm(targets[:, 3:], axis=1) < 1e-10)):
            raise ValueError('expected two finite torso-frame xyz+wxyz poses with nonzero quaternions')
        return targets.copy()

    @staticmethod
    def _error(goals, actual):
        rotation = (Rotation.from_quat(goals[:, 3:], scalar_first=True)
                    * Rotation.from_quat(actual[:, 3:], scalar_first=True).inv()).as_rotvec()
        error = np.concatenate([goals[:, :3]-actual[:, :3], rotation], axis=1)
        return error.ravel(), float(np.linalg.norm(error[:, :3], axis=1).max()), float(np.linalg.norm(rotation, axis=1).max())

    def _qp(self, h, g, c, lower, upper, *, stage=0, allow_retry=True):
        key = (stage, len(g), len(c))
        qp = self._qps.get(key)
        args = dict(H=h, g=g, C=c, l=lower, u=upper)
        start = perf_counter()
        if qp is None:
            qp = proxsuite.proxqp.dense.QP(len(g), 0, len(c))
            # HQP must preserve a primary solution more accurately than the
            # secondary feasibility tolerance, especially at velocity bounds.
            qp.settings.eps_abs = 1e-8 if self.mode == 'hierarchical' and stage == 0 else 1e-7
            qp.settings.eps_rel = 0.
            qp.settings.max_iter = 100
            qp.settings.max_iter_in = 100
            qp.init(**args)
            self._qps[key] = qp
        else:
            qp.settings.initial_guess = proxsuite.proxqp.InitialGuess.WARM_START_WITH_PREVIOUS_RESULT
            qp.update(**args, update_preconditioner=True)
        qp.solve()
        elapsed = (perf_counter()-start)*1000
        v = qp.results.x.copy()
        solved = qp.results.info.status == proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED
        legal = (np.isfinite(v).all() and np.all(c@v >= lower-2e-7)
                 and np.all(c@v <= upper+2e-7))
        if not (solved and legal) and allow_retry:
            # Bound warm-start recovery to one solve of the identical matrices.
            self._qps.pop(key)
            self.qp_cold_restarts += 1
            v, ok, retry_ms = self._qp(h, g, c, lower, upper, stage=stage, allow_retry=False)
            return v, ok, elapsed+retry_ms
        return v, solved and legal, elapsed

    def step(self, targets, q, *, dt=.01, posture=None, previous_velocity=None, target_twist=None,
             position_tolerance=.001, orientation_tolerance=.01):
        start = perf_counter()
        restarts_before = self.qp_cold_restarts
        goals = self._targets(targets)
        if not np.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError('dt must be finite and in (0, 0.1] seconds')
        if not (np.isfinite([position_tolerance, orientation_tolerance]).all()
                and position_tolerance > 0 and orientation_tolerance > 0):
            raise ValueError('positive finite pose tolerances required')
        q = np.asarray(q, dtype=float).copy()
        actual, jac = self.kinematics(q)
        arm = q[15:29]
        error, pe, ae = self._error(goals, actual)
        distances = self.geometry.distances(self.data)
        minimum = float(distances.min())
        qp_ms = 0.
        active_count = backtracks = 0

        def result(candidate, accepted, reason):
            poses, _ = self.kinematics(candidate)
            _, p, a = self._error(goals, poses)
            d = float(self.geometry.distances(self.data).min())
            return QPResult(candidate.copy(), bool(accepted), bool(accepted and p <= position_tolerance and a <= orientation_tolerance),
                            reason, p, a, d, (perf_counter()-start)*1000, qp_ms, 1, active_count, backtracks,
                            self.qp_cold_restarts-restarts_before)

        if (np.any(arm < self.limits[:, 0]-1e-9) or np.any(arm > self.limits[:, 1]+1e-9)
                or np.any(self.A@arm > self.b+1e-9)):
            return result(q, False, 'invalid_seed_limits')
        if self.collision and minimum < self.clearance-1e-9:
            return result(q, False, 'invalid_seed_collision')
        reference = arm if posture is None else np.asarray(posture, dtype=float)
        prev = np.zeros(14) if previous_velocity is None else np.asarray(previous_velocity, dtype=float)
        if reference.shape != (14,) or prev.shape != (14,) or not np.isfinite(np.r_[reference, prev]).all():
            raise ValueError('posture and previous_velocity must be finite arm vectors[14]')
        feedforward = np.zeros((2, 6)) if target_twist is None else np.asarray(target_twist, dtype=float)
        if feedforward.shape != (2, 6) or not np.isfinite(feedforward).all():
            raise ValueError('target_twist must be finite torso-frame [2,6], m/s and rad/s')

        # QP variable is joint velocity. Soft pose cost permits infeasible targets.
        desired = (8.*error).reshape(2, 6)+feedforward
        for sl, limit in [(slice(0, 3), .5), (slice(3, 6), 2.)]:
            norm = np.linalg.norm(desired[:, sl], axis=1)
            desired[:, sl] *= np.minimum(1., limit/np.maximum(norm, 1e-12))[:, None]
        weights = np.tile([1., 1., 1., .2, .2, .2], 2)
        task_jac = weights[:, None]*jac
        desired = weights*desired.ravel()
        sigma = np.linalg.svd(task_jac, compute_uv=False)[-1]
        damping = 1e-4 + .02*max(0., .03-sigma)**2
        h = task_jac.T@task_jac+damping*np.eye(14)
        g = -task_jac.T@desired
        secondary_h = 2e-5*np.eye(14)
        secondary_g = -1e-5*(2.*(reference-arm)+prev)
        if self.mode == 'weighted':
            h += secondary_h
            g += secondary_g

        # Joint boxes and vendor coupled wrist polygons remain hard constraints.
        lower = np.maximum(-self.velocity_limit, (self.limits[:, 0]-arm)/dt)
        upper = np.minimum(self.velocity_limit, (self.limits[:, 1]-arm)/dt)
        c = [np.eye(14), self.A]
        lower = [lower, np.full(len(self.b), -np.inf)]
        upper = [upper, (self.b-self.A@arm)/dt]
        if self.collision:
            distances, gradients = self.geometry.linearize(self.data, self.dadr)
            active = distances < self.activation_distance
            active_count = int(active.sum())
            # Keep fixed row dimensions so warm starts survive pair activation.
            c.append(gradients)
            damper = -4.*(distances-self.clearance)
            lower.append(np.where(active, damper, -np.inf))
            upper.append(np.full(len(distances), np.inf))
        c, lower, upper = np.vstack(c), np.concatenate(lower), np.concatenate(upper)
        velocity, ok, qp_ms = self._qp(h, g, c, lower, upper)
        if not ok:
            return result(q, False, 'qp_failed')
        if self.mode == 'hierarchical':
            # Preserve the achieved first-stage task velocity exactly, then
            # optimize posture/smoothing only in the remaining null space.
            _, singular, vh = np.linalg.svd(task_jac, full_matrices=True)
            null = vh[np.count_nonzero(singular > 1e-9):].T
            shifted = c@velocity
            # Carry the already-checked primary roundoff into this subproblem:
            # zero correction must remain feasible. Final constraints below
            # still use the original bounds and the same numerical tolerance.
            sub_lower = np.minimum(lower-shifted, 0.)
            sub_upper = np.maximum(upper-shifted, 0.)
            correction, ok, ms = self._qp(np.eye(null.shape[1]),
                                         null.T@(velocity+secondary_g/2e-5),
                                         c@null, sub_lower, sub_upper, stage=1)
            qp_ms += ms
            if not ok:
                return result(q, False, 'secondary_qp_failed')
            velocity += null@correction
            if np.any(c@velocity < lower-2e-7) or np.any(c@velocity > upper+2e-7):
                return result(q, False, 'secondary_constraint_residual')

        # ponytail: sampled nonlinear corridor, not continuous swept-volume proof.
        # Upgrade the proxies and corridor before any physical-control integration.
        for backtracks in range(12):
            candidate = q.copy()
            candidate[15:29] += dt*(.5**backtracks)*velocity
            delta = candidate[15:29]-arm
            samples = max(1, int(np.ceil(np.max(np.abs(delta))/.005)))
            valid = (np.all(candidate[15:29] >= self.limits[:, 0]-1e-9)
                     and np.all(candidate[15:29] <= self.limits[:, 1]+1e-9)
                     and np.all(self.A@candidate[15:29] <= self.b+1e-9))
            if self.collision and valid:
                for alpha in np.linspace(0., 1., samples+1)[1:]:
                    sample = q.copy()
                    sample[15:29] += alpha*delta
                    self.set_q(sample)
                    if self.geometry.distances(self.data).min() < self.clearance-1e-9:
                        valid = False
                        break
            if valid:
                return result(candidate, True, 'ok')
        return result(q, False, 'nonlinear_collision_hold')

    def solve(self, targets, q, *, max_steps=400, dt=.01, **kwargs):
        """Offline static IK. Integrated ticks are not one controller timestep."""
        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        start = perf_counter()
        restarts_before = self.qp_cold_restarts
        q = np.asarray(q, dtype=float).copy()
        total_qp = 0.
        reference = q[15:29].copy()
        for iteration in range(max_steps):
            r = self.step(targets, q, dt=dt, posture=reference, **kwargs)
            total_qp += r.qp_ms
            stalled = np.max(np.abs(r.q-q)) < 1e-9
            q = r.q
            if r.converged or not r.accepted or stalled:
                if stalled and r.accepted and not r.converged:
                    r.reason = 'stalled'
                break
        else:
            r.reason = 'iteration_limit'
        r.iterations = iteration+1
        r.elapsed_ms = (perf_counter()-start)*1000
        r.qp_ms = total_qp
        r.qp_restarts = self.qp_cold_restarts-restarts_before
        return r
