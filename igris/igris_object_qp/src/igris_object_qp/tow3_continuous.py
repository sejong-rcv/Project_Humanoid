"""TOW3 entry and continuous targets; QP/READY retain the legacy path."""
import json
from pathlib import Path

import numpy as np
from .continuous_tracking import ContinuousArmTracker
from .integrated_handover import IntegratedHandover

WAIST_VELOCITY_LIMIT_RAD_S = 2.2
WAIST_STREAM_PERIOD_S = .01
WAIST_AXIS_NAMES = ('waist_yaw', 'waist_roll', 'waist_pitch')


class Tow3ContinuousHandover(IntegratedHandover):
    def __init__(self, held_q, qp, ready_q, *, allow_waist=True, limits=None):
        super().__init__(held_q, qp, ready_q, allow_waist=allow_waist)
        self.tracker = ContinuousArmTracker(held_q, limits)
        self.stream_samples = None
        self._normal_tow3 = False
        self.waist_diagnostics = None
        self._previous_waist_input = None
        self.waist_linear_blend = False
        self._waist_interpolator = None
        self.waist_alignment_pending = None
        self.entry_target = None
        self.entry_duration = 2.
        self.handover_velocity_limit = None
        self._entry_samples = None

    def enable(self, source=None):
        super().enable()
        self.entry_target = None
        if source is not None:
            try:
                raw, target = self._condition_target(source)
                target[1:3] = raw[1:3]
                self.entry_target = target
                distance = np.abs(target[15:29]-self.q[15:29])
                vmax = self.tracker.limits.velocity.ravel()
                amax = vmax/self.tracker.limits.ramp_seconds
                # Peak derivatives of the quintic blend; quantize to planning ticks.
                duration = max(.8, 1.01*1.875*np.max(distance/vmax),
                    1.01*np.sqrt(10/np.sqrt(3)*np.max(distance/amax)))
                self.entry_duration = .02*float(np.ceil(duration/.02))
            except (ValueError, TypeError):
                pass  # The normal input-rejection path holds until valid input returns.

    def _bounded_arm_delta(self, delta, dt):
        if self.entry_target is not None and self.mode == 'TOW3' and not self.returning:
            u = np.clip((self.elapsed+np.array([0., .01]))/self.entry_duration, 0., 1.)
            blend = u**3*(10+u*(-15+6*u))
            self._entry_samples = np.tile(self.q, (2,1))
            self._entry_samples[:,15:29] = (self.origin
                + blend[:,None]*(self.entry_target[15:29]-self.origin))
            return self._entry_samples[-1,15:29]-self.q[15:29]
        if self._normal_tow3:
            return delta  # Per-axis v/a limiting is applied below, not in QP.
        return super()._bounded_arm_delta(delta, dt)

    def _bounded_waist_samples(self, start, candidates, period=WAIST_STREAM_PERIOD_S):
        samples=[]
        rate_limited=np.zeros(3,dtype=bool)
        previous=np.asarray(start,float)[:3].copy()
        limit = self.handover_velocity_limit or WAIST_VELOCITY_LIMIT_RAD_S
        max_delta=min(WAIST_VELOCITY_LIMIT_RAD_S, limit)*period-1e-10
        for candidate in candidates:
            q=np.asarray(candidate,float).copy()
            delta=q[:3]-previous
            bounded=np.clip(delta,-max_delta,max_delta)
            rate_limited |= np.abs(bounded-delta)>1e-12
            q[:3]=previous+bounded
            self.limits.validate(q)
            samples.append(q)
            previous=q[:3].copy()
        return np.asarray(samples),rate_limited

    def _advance_waist(self, start, target, steps=2):
        if self._waist_interpolator is None:
            commanded = np.asarray(start, dtype=float)[1:3].copy()
            requested = np.asarray(target, dtype=float)[1:3].copy()
            self._waist_interpolator = WaistTargetInterpolator(commanded)
            self.waist_alignment_pending = dict(
                commanded_waist_roll_pitch_rad=commanded.tolist(),
                tow3_waist_roll_pitch_rad=requested.tolist(),
                initial_target_minus_command_rad=(requested-commanded).tolist())
        self._waist_interpolator.velocity_limit = self.handover_velocity_limit or WAIST_VELOCITY_LIMIT_RAD_S
        return [self._waist_interpolator.step(target[1:3])
                for _ in range(steps)]


    def _record_waist_diagnostics(self, start, target, samples, rate_limited,
                                  source, dt, source_received_ns, sample_period=WAIST_STREAM_PERIOD_S):
        try:
            raw=np.asarray(source,dtype=float)
        except (TypeError,ValueError):
            raw=np.empty(0)
        stamp=source_received_ns if isinstance(source_received_ns,int) and source_received_ns>=0 else None
        previous_input=self._previous_waist_input
        input_roll_pitch=None
        input_interval=None
        if raw.shape==(31,) and np.isfinite(raw[1:3]).all():
            if stamp is None:
                if previous_input is not None:
                    input_interval=dt
                    input_roll_pitch=(raw[1:3]-previous_input[1])/input_interval
                self._previous_waist_input=(None,raw[1:3].copy())
            elif previous_input is not None and previous_input[0] is not None and stamp>previous_input[0]:
                input_interval=(stamp-previous_input[0])*1e-9
                input_roll_pitch=(raw[1:3]-previous_input[1])/input_interval
                self._previous_waist_input=(stamp,raw[1:3].copy())
            elif previous_input is None or previous_input[0] is None:
                self._previous_waist_input=(stamp,raw[1:3].copy())
        else:
            self._previous_waist_input=None
        required_rate=(target[:3]-start[:3])/dt
        input_rate=[float(required_rate[0]),None,None]
        if input_roll_pitch is not None:
            input_rate[1:]=[float(v) for v in input_roll_pitch]
        command_rates=np.diff(np.vstack((start[:3],samples[:,:3])),axis=0)/sample_period
        tracking_error=target[:3]-samples[-1,:3]
        velocity_limit = self.handover_velocity_limit or WAIST_VELOCITY_LIMIT_RAD_S
        over_rate=np.abs(required_rate)>velocity_limit+1e-9
        self.waist_diagnostics=dict(
            axis_order=list(WAIST_AXIS_NAMES),
            velocity_limit_rad_s=velocity_limit,
            acceleration_limit_rad_s2=velocity_limit/WAIST_RAMP_SECONDS,
            input_delta_rate_rad_s=input_rate,
            input_delta_interval_s=[float(dt),None if input_interval is None else float(input_interval),
                                    None if input_interval is None else float(input_interval)],
            input_sample_rate_hz=None if not input_interval else float(1./input_interval),
            required_target_rate_rad_s=required_rate.astype(float).tolist(),
            commanded_sample_rates_rad_s=command_rates.astype(float).tolist(),
            commanded_peak_rate_rad_s=np.max(np.abs(command_rates),axis=0).astype(float).tolist(),
            target_pose_rad=target[:3].astype(float).tolist(),
            commanded_pose_rad=samples[-1,:3].astype(float).tolist(),
            tracking_error_rad=tracking_error.astype(float).tolist(),
            rate_limited_axes=[WAIST_AXIS_NAMES[i] for i in np.flatnonzero(rate_limited)],
            over_rate_axes=[WAIST_AXIS_NAMES[i] for i in np.flatnonzero(over_rate)],
            source_received_ns=stamp,
        )

    def step(self, source, *, fresh, dt=.02, now=0., width_axis=0., waist_axis=0.,
             source_received_ns=None, shoulder_interpolation_enabled=True, live_source=None):
        if abs(dt-.02) > 1e-12:
            raise ValueError('TOW3 continuous bridge requires a 20ms planning tick')
        live_source = source if live_source is None else live_source
        start = self.q.copy()
        was_streaming = self.stream_samples is not None
        self.stream_samples = None
        self._entry_samples = None
        self.waist_linear_blend = False
        if self.entry_target is not None:
            if (not self.enabled or not fresh or source is None or self.mode != 'TOW3'
                    or self.arm_hold or self.at_ready or self.returning):
                self.entry_target = None
            else:
                try:
                    self._condition_target(source)  # A frozen goal must not mask invalid live input.
                except (ValueError, TypeError):
                    self.entry_target = None
                else:
                    axes = [*range(15,29), *([1,2] if self.allow_waist else [])]
                    if (not self.reanchor and self.elapsed >= self.entry_duration
                            and np.max(np.abs(self.q[axes]-self.entry_target[axes])) < 1e-8):
                        self.entry_target = None
                        self.elapsed = max(self.elapsed, 2.)
                    else:
                        source = self.entry_target
        self._normal_tow3 = bool(
            self.mode == 'TOW3' and self.enabled and fresh and source is not None
            and not self.reanchor and self.elapsed >= 2.
            and self.entry_target is None
            and not self.arm_hold and not self.at_ready and not self.returning)
        try:
            target, status = super().step(source, fresh=fresh, dt=dt, now=now,
                                         width_axis=width_axis, waist_axis=waist_axis)
            if self.entry_target is not None and status == 'TRACKING':
                status = 'BLENDING'
            continuous = self._normal_tow3 and self.mode == 'TOW3' and status == 'TRACKING'
        finally:
            self._normal_tow3 = False
        active_tow3_waist = bool(
            self.allow_waist and self.mode == 'TOW3' and self.enabled and fresh
            and source is not None and not self.returning and not self.at_ready
            and (status in ('BLENDING', 'TRACKING', 'ARM_HOLD')
                 or (isinstance(status, str) and status.startswith('QP_REJECTED_TO_TOW3_'))))
        waist_positions = self._advance_waist(start, target, steps=2) if active_tow3_waist else None
        if not active_tow3_waist:
            self._waist_interpolator = None
        if self._entry_samples is not None:
            try:
                if active_tow3_waist:
                    self._entry_samples[:,1:3] = waist_positions
                    self._entry_samples[:,0] = start[0]+np.array([.5,1.])*(target[0]-start[0])
                samples,rate_limited = self._bounded_waist_samples(start,self._entry_samples)
            except Exception:
                self.q = start
                self.tracker.reset(start)
                raise
            self.stream_samples = samples
            self.q = samples[-1].copy()
            self.tracker.reset(self.q)
            self._record_waist_diagnostics(start,target,samples,rate_limited,
                live_source,dt,source_received_ns)
            return self.q.copy(), status
        if not continuous:
            if active_tow3_waist:
                # During the recovery arm blend, keep its 20ms target unchanged but
                # make the segment linear so the per-waist 2.2 rad/s cap can be
                # passed to Core. The waist target is advanced, not discarded.
                try:
                    filtered_target = target.copy()
                    filtered_target[1:3] = waist_positions[-1]
                    samples,rate_limited=self._bounded_waist_samples(start,[filtered_target],dt)
                    rate_limited[1:3] |= np.abs(target[1:3]-samples[-1,1:3])>1e-9
                except Exception:
                    self.q=start
                    self.tracker.reset(start)
                    raise
                self.q=samples[-1].copy()
                self.tracker.reset(self.q)
                self.waist_linear_blend=True
                self._record_waist_diagnostics(start,target,samples,rate_limited,
                    live_source,dt,source_received_ns,sample_period=dt)
                return self.q.copy(),status
            self.tracker.reset(target)
            self.waist_diagnostics = None
            self._previous_waist_input = None
            return target, status
        if not was_streaming:
            self.tracker.reset(start)
        candidates=[]
        try:
            for index, fraction in enumerate((.5,1.)):
                q=self.tracker.step(target,
                    shoulder_interpolation_enabled=shoulder_interpolation_enabled)
                # Keep app-owned yaw interpolation; filter only PJS roll/pitch.
                q[0]=start[0]+fraction*(target[0]-start[0])
                if self.allow_waist:
                    q[1:3]=waist_positions[index]
                candidates.append(q)
            samples,rate_limited=self._bounded_waist_samples(start,candidates)
            rate_limited[1:3] |= np.abs(target[1:3]-samples[-1,1:3])>1e-9
        except Exception:
            self.q=start
            self.tracker.reset(start)
            raise  # Never publish a partly validated batch.
        self.stream_samples=samples
        self.q=samples[-1].copy()
        self.tracker.q=self.q.copy()
        self._record_waist_diagnostics(start,target,samples,rate_limited,
            live_source,dt,source_received_ns)
        return self.q.copy(), status

    def acknowledge(self, applied_q):
        """Core projection/rejection: discard the unpublished remainder."""
        self.q = self.tracker._vector(applied_q)
        self.tracker.reset(self.q)
        self.stream_samples = None
        self.reanchor = True
        self._waist_interpolator = None
        self.waist_alignment_pending = None
        self.entry_target = None

    def acknowledge_load(self, applied_q):
        """Discard unissued samples without entering an unfiltered transition."""
        self.q = self.tracker._vector(applied_q)
        self.tracker.reset(self.q)
        self.stream_samples = None
        if self._waist_interpolator is not None:
            self._waist_interpolator.reset(self.q[1:3])


def send_handover_target(motion, bridge, q, *, allow_waist, stopped, observation_context=None):
    # Scoped provenance only; never touch the bridge/tracker reference state.
    observing = (getattr(motion, '_load_observer', None) is not None
                 or getattr(motion, '_tow_load_filter', None) is not None)
    if observing:
        try:
            context = dict(observation_context or {})
            context.update(source='send_handover_target', source_mode=getattr(bridge, 'mode', 'unknown'))
            context['normal_tow3'] = bool(
                isinstance(bridge, Tow3ContinuousHandover)
                and context.get('status') == 'TRACKING' and context.get('input_fresh') is True
                and bridge.stream_samples is not None and bridge.mode == 'TOW3'
                and bridge.enabled and not bridge.reanchor and not bridge.arm_hold
                and not bridge.returning and not bridge.at_ready)
            motion._load_observation_context = context
        except Exception:
            motion._load_observation_context = None
            motion.load_observation_errors += 1
            if getattr(motion, '_tow_load_filter', None) is not None:
                raise RuntimeError('TOW3 load filter context unavailable')
    try:
        return _send_handover_target(motion, bridge, q, allow_waist=allow_waist, stopped=stopped)
    finally:
        if observing:
            motion._load_observation_context = None


def _send_handover_target(motion, bridge, q, *, allow_waist, stopped):
    """Single existing motion owner. Return False only on an explicit stop.

    No background publisher and no acceleration/feedforward changes to LowCmd.
    TOW3 entry and normal tracking send two 10ms position samples through Core.
    Core checks every sample. This is a nominal cadence,
    not a hard-real-time scheduler or a measured 100Hz guarantee.
    """
    from igris_core import URDF_JOINT_NAMES
    bridge.boundary_warning = ''
    def acknowledge_boundary(result):
        bridge.acknowledge(result['applied_target_q'])
        bridge.boundary_warning = 'PJS/관절 경계 보정: 안전 목표 유지, 세션 계속 — '+str(result.get('reason') or '')
    samples = getattr(bridge, 'stream_samples', None)
    def command(pose):
        values = dict(zip(URDF_JOINT_NAMES[15:29], pose[15:29]))
        if allow_waist:
            values.update(waist_yaw=float(pose[0]),waist_roll=float(pose[1]),
                          waist_pitch=float(pose[2]))
        return values
    if samples is None:
        if getattr(bridge,'waist_linear_blend',False):
            velocity_limits=bridge.tracker.limits.core_velocity_limits()
            if allow_waist:
                velocity_limits.update({name: WAIST_VELOCITY_LIMIT_RAD_S for name in WAIST_AXIS_NAMES})
            result=motion.servo(command(q),duration=.02,interpolation='linear',
                         velocity_limits=velocity_limits)
        else:
            result=motion.servo(command(q), duration=.02)
        if result and result.get('boundary_projected'):
            acknowledge_boundary(result)
        return True
    velocity_limits = bridge.tracker.limits.core_velocity_limits()
    if allow_waist:
        velocity_limits.update({name: WAIST_VELOCITY_LIMIT_RAD_S for name in WAIST_AXIS_NAMES})
    if bridge.handover_velocity_limit is not None:
        velocity_limits = {name: min(limit, bridge.handover_velocity_limit)
                           for name, limit in velocity_limits.items()}
    for sample_index, sample in enumerate(samples):
        if stopped(): return False
        result = motion.servo(command(sample), duration=.01, interpolation='linear',
                              velocity_limits=velocity_limits)
        projected = bool(result and result.get('boundary_projected'))
        if result and (projected or result.get('load_filtered')):
            if projected:
                acknowledge_boundary(result)
            else:
                bridge.acknowledge_load(result['applied_target_q'])
            # Discard remaining ARM targets, not their time slots. Otherwise a
            # 20ms planner would run twice as fast during load suppression.
            for tail in samples[sample_index+1:]:
                if stopped(): return False
                hold=bridge.q.copy()
                if allow_waist and not projected: hold[0]=tail[0]
                held=motion.servo(command(hold),duration=.01,interpolation='linear',
                    velocity_limits=velocity_limits)
                if held and held.get('boundary_projected'):
                    acknowledge_boundary(held)
                    projected = True
                elif projected:
                    bridge.acknowledge(held['applied_target_q'] if held else hold)
                else:
                    bridge.acknowledge_load(held['applied_target_q'] if held else hold)
            return True  # Next planner tick reads latest input; no stale batch.
    return True


def append_waist_velocity_event(directory, bridge, *, at, received_ns=None, status=None):
    """Persist over-limit/catch-up telemetry without modifying command state.

    Rows preserve the received-input/setpoint rates, actual 10ms command rates,
    and any residual error to the latest target.
    """
    diagnostics = getattr(bridge, 'waist_diagnostics', None)
    if not diagnostics:
        return False
    input_rates = diagnostics.get('input_delta_rate_rad_s') or []
    required = diagnostics.get('required_target_rate_rad_s') or []
    error = diagnostics.get('tracking_error_rad') or []
    limit = float(diagnostics.get('velocity_limit_rad_s', WAIST_VELOCITY_LIMIT_RAD_S))
    rate_limited = diagnostics.get('rate_limited_axes') or []
    over_input = any(value is not None and abs(float(value)) > limit+1e-9 for value in input_rates)
    over_target = any(abs(float(value)) > limit+1e-9 for value in required)
    residual = any(abs(float(value)) > .002 for value in error)
    if not (rate_limited or over_input or over_target or residual):
        return False
    event = dict(at=float(at), input_received_ns=received_ns, status=status, **diagnostics)
    with (Path(directory)/'waist_velocity_events.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(event, separators=(',', ':'), allow_nan=False)+'\n')
    return True
WAIST_RAMP_SECONDS = .25  # Offline starting point, not hardware-validated.
WAIST_ACCELERATION_LIMIT_RAD_S2 = WAIST_VELOCITY_LIMIT_RAD_S / WAIST_RAMP_SECONDS


class WaistTargetInterpolator:
    """Latest-target, bounded-velocity/acceleration filter for roll and pitch."""

    def __init__(self, position):
        self.velocity_limit = WAIST_VELOCITY_LIMIT_RAD_S
        self.reset(position)

    def reset(self, position):
        position = np.asarray(position, dtype=float)
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError('two finite waist roll/pitch positions required')
        self.position = position.copy()
        self.velocity = np.zeros(2, dtype=float)

    def step(self, target, dt=WAIST_STREAM_PERIOD_S):
        target = np.asarray(target, dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise ValueError('two finite waist roll/pitch targets required')
        if not np.isfinite(dt) or not 0 < dt <= WAIST_STREAM_PERIOD_S + 1e-12:
            raise ValueError('waist interpolation tick must be in (0, 10ms]')

        velocity_limit = min(self.velocity_limit, WAIST_VELOCITY_LIMIT_RAD_S)
        acceleration_limit = velocity_limit / WAIST_RAMP_SECONDS
        acceleration_step = acceleration_limit * dt
        for index in range(2):
            error = target[index] - self.position[index]
            direction = float(np.sign(error))
            speed = min(velocity_limit,
                        np.sqrt(2. * acceleration_limit * abs(error)))
            desired_velocity = direction * speed
            velocity = self.velocity[index] + np.clip(
                desired_velocity - self.velocity[index], -acceleration_step, acceleration_step)
            velocity = float(np.clip(velocity, -velocity_limit, velocity_limit))
            step_delta = velocity * dt
            if (direction != 0. and direction * step_delta > 0.
                    and abs(error) <= abs(step_delta)):
                terminal_velocity = error / dt
                if abs(terminal_velocity-self.velocity[index]) <= acceleration_step + 1e-12:
                    velocity = terminal_velocity
                    step_delta = error
            self.position[index] += step_delta
            self.velocity[index] = velocity
        return self.position.copy()



def append_waist_alignment_event(directory, bridge, *, at, received_ns=None,
                                snapshot=None, status=None):
    """Log the initial command/TOW3/LowState alignment; never gates control."""
    alignment = getattr(bridge, 'waist_alignment_pending', None)
    if not alignment:
        return False
    event = dict(at=float(at), input_received_ns=received_ns, status=status, **alignment)
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    joint_q = snapshot.get('joint_q')
    joint_dq = snapshot.get('joint_dq')
    for key, values, field in (
            ('joint_q', joint_q, 'measured_waist_roll_pitch_rad'),
            ('joint_dq', joint_dq, 'measured_waist_roll_pitch_velocity_rad_s')):
        try:
            vector = np.asarray(values, dtype=float)
            if vector.shape == (31,) and np.isfinite(vector).all():
                event[field] = vector[1:3].tolist()
        except (TypeError, ValueError):
            pass
    measured = event.get('measured_waist_roll_pitch_rad')
    if measured is not None:
        commanded = alignment['commanded_waist_roll_pitch_rad']
        requested = alignment['tow3_waist_roll_pitch_rad']
        event['measured_minus_command_rad'] = (np.asarray(measured)-commanded).tolist()
        event['tow3_target_minus_measured_rad'] = (np.asarray(requested)-measured).tolist()
    event['lowstate_age_s'] = (snapshot.get('ages_s') or {}).get('lowstate')
    if snapshot.get('snapshot_error'):
        event['snapshot_error'] = str(snapshot['snapshot_error'])
    with (Path(directory)/'waist_alignment_events.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(event, separators=(',', ':'), allow_nan=False)+'\n')
    bridge.waist_alignment_pending = None
    return True
