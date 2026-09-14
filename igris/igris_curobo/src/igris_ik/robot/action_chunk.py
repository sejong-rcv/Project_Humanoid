"""Policy pose chunks -> timestamp-preserving, C1 joint trajectories; no robot I/O."""
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import LinearConstraint, minimize

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import UPPER_BODY_SDK_INDICES, URDF_JOINT_NAMES
from igris_ik.geometry import Pose, UpperBodyTargets, _vector
from igris_ik.realtime.torso_arms import TorsoArmIK
from igris_ik.robot.trajectory import _positive_finite, _slerp_wxyz
from igris_ik.robot.trajectory_planner import PlanFailure
from igris_ik.vendor_limits import coupled_halfspaces


@dataclass(frozen=True)
class PoseActionChunk:
    """Future poses at dt, 2*dt, ... in the torso frame; yaw is SDK motor radians.

    left/right have shape (K, 7), xyz metres followed by wxyz. There is no HMD,
    gripper, body tracking, delta integration, or position scaling in this API.
    """
    left: np.ndarray
    right: np.ndarray
    waist_yaw: np.ndarray
    dt_s: float = .05
    frame: str = "torso"

    def __post_init__(self):
        if self.frame != "torso":
            raise ValueError("ActionChunkIK requires torso poses; explicitly transform pelvis data first")
        object.__setattr__(self, 'dt_s', _positive_finite(self.dt_s, 'dt_s'))
        for name in ('left', 'right'):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            if values.ndim != 2 or values.shape[1] != 7 or len(values) < 1:
                raise ValueError(f'{name} must have shape (K, 7), K >= 1')
            for row in values:
                pose = Pose(row[:3], row[3:])
                row[3:] = pose.wxyz
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if self.left.shape != self.right.shape:
            raise ValueError('left and right must have the same horizon')
        object.__setattr__(self, 'waist_yaw', _vector(self.waist_yaw, len(self.left), 'waist_yaw'))


@dataclass(frozen=True)
class JointActionChunk:
    """Motor-space knots including t=0, with constant acceleration per interval.

    sample() evaluates the validated quadratic segments, NOT linear interpolation
    of q. Full SDK arrays include locked observation columns for FK only; publish
    only UPPER_BODY_SDK_INDICES through the existing guarded command path.
    """
    dt_s: float
    q_sdk: np.ndarray
    dq_sdk: np.ndarray
    ddq_sdk: np.ndarray
    diagnostics: dict

    def __post_init__(self):
        object.__setattr__(self, 'dt_s', _positive_finite(self.dt_s, 'dt_s'))
        for name in ('q_sdk', 'dq_sdk', 'ddq_sdk'):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.ndim != 2 or value.shape[1] != 31 or not np.isfinite(value).all():
                raise ValueError(f'{name} must be a finite (samples, 31) array')
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if (len(self.ddq_sdk) < 1 or self.q_sdk.shape != self.dq_sdk.shape
                or len(self.q_sdk) != len(self.ddq_sdk)+1):
            raise ValueError('q/dq need K+1 knots; ddq needs K intervals')

    @property
    def duration_s(self):
        return len(self.ddq_sdk) * self.dt_s

    def sample(self, times_s):
        """Return q, dq, ddq at scalar or array times, without extrapolation."""
        times = np.asarray(times_s, dtype=float)
        if not np.isfinite(times).all() or np.any(times < 0) or np.any(times > self.duration_s):
            raise ValueError('sample times must be within the planned horizon')
        indices = np.minimum((times / self.dt_s).astype(int), len(self.ddq_sdk)-1)
        local = (times - indices*self.dt_s)[..., None]
        acceleration = self.ddq_sdk[indices]
        return (self.q_sdk[indices] + local*self.dq_sdk[indices] + .5*local**2*acceleration,
                self.dq_sdk[indices] + local*acceleration, acceleration.copy())


def _integrate(q0, v0, accelerations, dt):
    velocities = np.vstack((v0, v0 + dt*np.cumsum(accelerations, axis=0)))
    positions = np.vstack((q0, q0 + np.cumsum(dt*velocities[:-1] + .5*dt**2*accelerations, axis=0)))
    return positions, velocities


def _fit_accelerations(reference, q0, v0, dt, lower, upper, vmax, amax, smoothing_rad):
    """Convex, horizon-wide temporal refinement around cuRobo's arm IK seeds."""
    count, dof = reference.shape
    row, col = np.indices((count, count))
    position = np.where(row >= col, row-col+.5, 0.) * dt**2 * amax
    velocity = np.tril(np.ones((count, count))) * dt * amax
    baseline = q0 + np.arange(1, count+1)[:, None]*dt*v0
    matrix = np.vstack((position, velocity))
    # Scale radians so SLSQP's stopping criterion resolves milliradian differences.
    design = position / .01
    hessian = design.T @ design + (smoothing_rad/.01)**2*np.eye(count)
    linear = design.T @ ((reference-baseline)/.01)
    unconstrained = cho_solve(cho_factor(hessian), linear)
    result = np.empty((count, dof))
    for joint in range(dof):
        constraint = LinearConstraint(matrix,
            np.r_[lower[joint]-baseline[:, joint], np.full(count, -vmax-v0[joint])],
            np.r_[upper[joint]-baseline[:, joint], np.full(count, vmax-v0[joint])])
        candidate = unconstrained[:, joint]
        projected = matrix @ candidate
        if (np.all(np.abs(candidate) <= 1.) and np.all(projected >= constraint.lb)
                and np.all(projected <= constraint.ub)):
            result[:, joint] = candidate * amax
            continue
        rhs = linear[:, joint]
        fit = minimize(lambda x: (float(x @ hessian @ x - 2*rhs @ x), 2*(hessian @ x-rhs)),
                       np.zeros(count), jac=True, method='SLSQP', bounds=[(-1., 1.)]*count,
                       constraints=constraint, options={'ftol': 1e-10, 'maxiter': 100})
        if not fit.success or not np.isfinite(fit.x).all():
            raise PlanFailure(-1, ('temporal_optimization',))
        result[:, joint] = fit.x * amax
    return result


class ActionChunkIK:
    """Two-stage trajectory IK: local cuRobo seeds, then constrained temporal fit.

    Use a dedicated, warmed TorsoArmIK with recovery disabled and control_dt_s
    equal to the policy timestep. Planning never updates an execution queue. The
    caller supplies q/dq at the intended splice time, including pressure commands.
    """
    def __init__(self, ik: TorsoArmIK, *, max_velocity_rad_s=.5,
                 max_acceleration_rad_s2=2., smoothing_rad=.002, validation_dt_s=.02):
        if not isinstance(ik, TorsoArmIK) or ik.config.recovery_after_frames:
            raise ValueError('use TorsoArmIK with recovery_after_frames=0')
        if not ik.config.self_collision_check:
            raise ValueError('action chunks require self collision checking')
        self.ik = ik
        self.vmax = _positive_finite(max_velocity_rad_s, 'max_velocity_rad_s')
        if self.vmax > min(ik.config.velocity_limit_rad_s[n] for n in ('arm', 'waist')):
            raise ValueError('trajectory velocity limit exceeds IK arm/waist limits')
        self.amax = _positive_finite(max_acceleration_rad_s2, 'max_acceleration_rad_s2')
        self.smoothing = _positive_finite(smoothing_rad, 'smoothing_rad')
        self.validation_dt = _positive_finite(validation_dt_s, 'validation_dt_s')
        self.indices = UPPER_BODY_SDK_INDICES
        self.halfspaces = coupled_halfspaces([URDF_JOINT_NAMES[i] for i in self.indices])

    def plan(self, q_start, dq_start, chunk: PoseActionChunk, *, joint_offsets=None):
        started = time.perf_counter()
        if not isinstance(chunk, PoseActionChunk):
            raise ValueError('chunk must be a PoseActionChunk')
        if not math.isclose(chunk.dt_s, self.ik.config.control_dt_s, rel_tol=1e-9):
            raise ValueError('chunk dt_s must equal the IK control_dt_s')
        q0 = RobotConfiguration.from_sdk(q_start).q_sdk
        if np.max(np.abs(q0[1:3])) > 1e-8:
            raise PlanFailure(0, ("initial_waist_roll_pitch_not_zero",))
        v0 = _vector(dq_start, 31, 'dq_start').copy()
        v0[np.setdiff1d(np.arange(31), self.indices)] = 0.
        # Use the same numerical tolerance as the output check so a bounded
        # endpoint can be carried into the next chunk without changing q/dq.
        if np.any(np.abs(v0[self.indices]) > self.vmax+1e-7) or np.any(np.abs(v0[1:3]) > 1e-9):
            raise PlanFailure(0, ('initial_velocity',))
        # Serialize the complete transaction, not individual solves sharing CUDA buffers.
        with self.ik._lock:
            warm = self.ik.warm_start()
            locked = q0.copy()
            for name, value in self.ik.model.locked_joint_values.items():
                locked[URDF_JOINT_NAMES.index(name)] = value
            offsets = self.ik.model._joint_offsets.copy()
            try:
                self.ik.lock_to(q0, joint_offsets=joint_offsets)
                planned = self._plan(q0, v0, chunk)
            finally:
                self.ik.lock_to(locked, preserve_warm_start=True, joint_offsets=offsets)
                self.ik.restore_warm_start(warm)
        planned.diagnostics['frame'] = 'torso'
        planned.diagnostics['waist_roll_pitch_rad'] = [0., 0.]
        planned.diagnostics['total_s'] = time.perf_counter()-started
        return planned

    def _plan(self, q0, v0, chunk):
        started = time.perf_counter()
        dt, count = chunk.dt_s, len(chunk.left)
        initial = self.ik.forward(q0)
        check = self.ik.check_configuration(q0, initial, update_warm_start=True)
        if not check.success:
            raise PlanFailure(0, ('initial_configuration', *check.reasons))
        # Seed local IK with the real splice velocity, avoiding global branch selection.
        position, _, failures = self.ik.warm_start()
        velocity = position.new_tensor(self.ik.joint_map.sdk_to_active(v0)).view_as(position)
        self.ik.restore_warm_start((position, velocity, failures))
        targets = [initial]
        seed = q0.copy()
        references = []
        ik_times = []
        for index in range(count):
            target = UpperBodyTargets(Pose(chunk.left[index, :3], chunk.left[index, 3:]),
                                      Pose(chunk.right[index, :3], chunk.right[index, 3:]),
                                      torso=initial.torso)
            seed[0] = chunk.waist_yaw[index]  # pass-through for full-body safety only
            result = self.ik.solve(seed, target)
            if not result.success or result.diagnostics.used_global:
                raise PlanFailure(index+1, result.reasons or ('solver_recovery',))
            seed = result.q_sdk.copy()
            references.append(seed)
            targets.append(target)
            ik_times.append(result.diagnostics.solve_time_s)
        seeded_s = time.perf_counter()
        references = np.asarray(references)
        lower, upper = self.ik.model.full_joint_limits()
        accelerations = np.zeros((count, 31))
        accelerations[:, 15:29] = _fit_accelerations(references[:, 15:29], q0[15:29], v0[15:29], dt,
            lower[15:29], upper[15:29], self.vmax, self.amax, self.smoothing)
        # Waist is prescribed at every knot, never traded against EE or smoothing costs.
        yaw, yaw_velocity = q0[0], v0[0]
        for index, target_yaw in enumerate(chunk.waist_yaw):
            acceleration = 2*(target_yaw-yaw-dt*yaw_velocity)/dt**2
            accelerations[index, 0] = acceleration
            yaw, yaw_velocity = target_yaw, yaw_velocity+dt*acceleration
        positions, velocities = _integrate(q0, v0, accelerations, dt)
        for name, values, limit in (('velocity_limit', velocities, self.vmax),
                                    ('acceleration_limit', accelerations, self.amax)):
            invalid = np.flatnonzero(np.any(np.abs(values[:, self.indices]) > limit+1e-7, axis=1))
            if len(invalid):
                raise PlanFailure(int(invalid[0]), (name,))
        fitted_s = time.perf_counter()
        plan = JointActionChunk(dt, positions, velocities, accelerations, {})
        # Joint and coupled-polygon maxima can fall between knots: check their exact
        # quadratic extrema as well as the regular FK/collision validation samples.
        a, _ = self.halfspaces
        directions = np.vstack((np.eye(len(self.indices)), a))
        projected_v = velocities[:-1, self.indices] @ directions.T
        projected_a = accelerations[:, self.indices] @ directions.T
        roots = np.divide(-projected_v, projected_a, out=np.full_like(projected_v, -1.),
                          where=np.abs(projected_a) > 1e-12)
        interval, column = np.where((roots > 0.) & (roots < dt))
        # ponytail: sampled self-collision/Cartesian corridor, not continuous collision
        # certification or nonlinear horizon optimization. Invalid fits reject atomically.
        spacing = min(self.validation_dt, .01/self.vmax)
        times = np.unique(np.r_[np.linspace(0., plan.duration_s, math.ceil(plan.duration_s/spacing)+1),
                                np.arange(count+1)*dt, interval*dt+roots[interval, column]])
        q_samples, _, _ = plan.sample(times)
        errors = []
        for stamp, q in zip(times, q_samples):
            segment = min(int(stamp/dt), count-1)
            amount = (stamp-segment*dt)/dt
            first, second = targets[segment:segment+2]
            def interpolate(name):
                left, right = getattr(first, name), getattr(second, name)
                return Pose((1-amount)*left.position+amount*right.position,
                            _slerp_wxyz(left.wxyz, right.wxyz, amount))
            target = UpperBodyTargets(interpolate('left'), interpolate('right'), torso=interpolate('torso'))
            checked = self.ik.check_configuration(q, target)
            if not checked.success:
                raise PlanFailure(segment+1, ('trajectory_validation', *checked.reasons))
            errors.append((checked.diagnostics.max_hand_position_error_m,
                           checked.diagnostics.max_hand_orientation_error_rad))
        plan.diagnostics.update(
            total_s=time.perf_counter()-started, seed_s=seeded_s-started,
            temporal_fit_s=fitted_s-seeded_s, validation_s=time.perf_counter()-fitted_s,
            ik_s=ik_times, validation_samples=len(times),
            max_position_error_m=float(np.max(np.array(errors)[:, 0])),
            max_orientation_error_rad=float(np.max(np.array(errors)[:, 1])),
            max_velocity_rad_s=float(np.max(np.abs(velocities[:, self.indices]))),
            max_acceleration_rad_s2=float(np.max(np.abs(accelerations[:, self.indices]))),
            raw_max_velocity_rad_s=float(np.max(np.abs(np.diff(np.vstack((q0, references)), axis=0)/dt))),
            time_scale=1.)
        return plan
