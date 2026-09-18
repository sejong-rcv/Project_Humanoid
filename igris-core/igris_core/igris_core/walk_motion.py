"""Motion adapter for upper-body PJS commands while WALK_LOW owns the legs.

Backend contract: snapshot -> fresh/mode/joint_q/joint_dq; acquire/publish/release;
clock/sleep_until. No mode, power, torque, HOME, or STOP services are called.
"""
import math
import numpy as np

from .robot import Motion, _finite_vector, _normalise_positive
from .joints import ARM_INDICES, UPPER_BODY_INDICES, URDF_JOINT_NAMES
from .manufacturer import JOINT_POSITION_MIN, JOINT_POSITION_MAX
from .safe_set import ManufacturerSafeSet
from .streaming import upper_body_gains
from .joint_trajectory import JointTrajectory


class WalkLowMotion(Motion):
    rate_hz = 100.

    def __init__(self, backend, *, gains, safety, command_waist,
                 max_velocity_rad_s, tracking_error_limit_rad):
        self._backend = backend
        for name in ('snapshot','acquire','publish','release','clock','sleep_until'):
            if not callable(getattr(backend,name,None)):
                raise TypeError(f'WALK_LOW transport requires {name}()')
        self.indices = tuple(UPPER_BODY_INDICES if command_waist else ARM_INDICES)
        self._indices = list(self.indices)
        self._kp,self._kd = upper_body_gains(gains,command_waist=command_waist)
        self._safety_layer = safety
        if not callable(getattr(safety,'command_guard',None)):
            raise TypeError('WALK_LOW requires a full-posture command_guard')
        self._max_velocity_rad_s = _normalise_positive(max_velocity_rad_s,'max_velocity_rad_s',default=.5)
        self._tracking_error_limit_rad = _normalise_positive(tracking_error_limit_rad,'tracking_error_limit_rad',default=.5)
        self._duration_unit = 's'
        self._minimum_motion_duration_s = 1.
        self._entered = False
        safe_set = ManufacturerSafeSet()
        self._polygons = [p.scaled(safe_set.coefficient) for (group,space),p in safe_set.polygons.items()
                          if space=='joint' and (p.x_axis in self.indices or p.y_axis in self.indices)]
        self.trace = []
        self.status = dict(completed=False,submitted_samples=0,skipped_samples=0,max_lateness_s=0.)

    def _state(self):
        state = self._backend.snapshot()
        if state.get('fresh') is not True or state.get('mode') != 'WALK_LOW':
            raise RuntimeError('fresh WALK_LOW state required')
        q = np.asarray(_finite_vector(state.get('joint_q'),'joint q'))
        dq = np.asarray(_finite_vector(state.get('joint_dq'),'joint dq'))
        return q,dq

    def __enter__(self):
        q,dq = self._state()
        if np.abs(dq[self._indices]).max() > .05:
            raise ValueError('stationary upper body required before Motion')
        self._validate_target(q)
        self._check_corridor(q,q)
        self._start_q = q.copy()
        self._current_q = q.copy()
        self._backend.acquire()
        try:
            after,_ = self._state()
            if np.abs(after[self._indices]-q[self._indices]).max() > .01:
                raise RuntimeError('upper body moved before first publish')
        except BaseException:
            self._backend.release()
            raise
        self._entered = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._backend.release()  # transport retains the last valid hold, never sends STOP
        self._entered = False
        return False

    def _validate_target(self, target):
        q = np.asarray(_finite_vector(target,'joint target'))
        for i in self.indices:
            if q[i] < JOINT_POSITION_MIN[i]-1e-9 or q[i] > JOINT_POSITION_MAX[i]+1e-9:
                raise ValueError(f'{URDF_JOINT_NAMES[i]} target outside manufacturer limits')
        for p in self._polygons:
            if not p.contains((q[p.x_axis],q[p.y_axis])):
                raise ValueError(f'manufacturer safe-set rejected {p.name}')

    def _check_corridor(self, previous, candidate):
        reason = self._safety_layer.command_guard(previous,candidate)
        if reason:
            raise ValueError(f'WALK_LOW trajectory rejected: {reason}')

    def _stream(self, target, duration, *, origin=None):
        self._require_entered()
        origin = np.asarray(self._current_q if origin is None else origin).copy()
        target = np.asarray(target).copy()
        delta = target-origin
        if np.any(np.abs(delta[[i for i in range(31) if i not in self.indices]])>1e-9):
            raise ValueError('WALK_LOW motion may only change owned upper-body joints')
        if 1.875*np.abs(delta[self._indices]).max()/duration > self._max_velocity_rad_s+1e-9:
            raise ValueError('servo trajectory exceeds velocity limit')
        measured,_ = self._state()
        start=measured.copy(); start[self._indices]=origin[self._indices]
        end=measured.copy(); end[self._indices]=target[self._indices]
        self._check_corridor(start,end)
        def sample(t):
            u=min(1.,t/duration)
            return origin+(10*u**3-15*u**4+6*u**5)*delta
        self._play(sample,duration)

    def servo(self, targets, *, unit='rad', duration=3, duration_unit=None, rebase_from_state=False):
        if rebase_from_state:
            raise ValueError('WALK_LOW uses the continuous command origin; re-arm to rebase from state')
        return super().servo(targets,unit=unit,duration=duration,duration_unit=duration_unit)

    def follow_trajectory(self, trajectory):
        self._require_entered()
        self.status['completed']=False
        if not isinstance(trajectory,JointTrajectory):
            raise TypeError('expected JointTrajectory')
        trajectory.check_position_limits(JOINT_POSITION_MIN,JOINT_POSITION_MAX,self.indices)
        if trajectory.derivative_bound(1,self.indices)>self._max_velocity_rad_s+1e-9:
            raise ValueError('trajectory exceeds velocity limit')
        if np.abs(trajectory.sample(0)[self._indices]-np.asarray(self._current_q)[self._indices]).max()>1e-6:
            raise ValueError('trajectory must start at current command; use servo for approach')
        self._play(trajectory.sample,trajectory.duration_s)

    def follow_stream(self, sample):
        """Sample an online command at 100 Hz until it returns None.

        ``sample(elapsed_wall_seconds)`` must not run IK or wait for a new
        target. Use a separate producer and retain a valid stopping/hold path
        when no update is available. The same state and corridor gates apply.
        """
        self._require_entered()
        if not callable(sample):
            raise TypeError('online sample must be callable')
        self._play(sample, None)

    def _play(self, sample, duration):
        # Validate just before each deadline, then wait, rather than putting a
        # variable FK computation between the deadline and the send operation.
        started=self._backend.clock()+.03
        count=None if duration is None else int(math.ceil(duration*self.rate_hz))
        last=self._backend.clock()
        index=0
        self.status['completed']=False
        while count is None or index<=count:
            t=index/self.rate_hz if count is None else min(index/self.rate_hz,duration)
            deadline=started+t
            self._backend.sleep_until(max(started-.01,deadline-.01))
            checked_at=self._backend.clock()
            measured,_=self._state()
            state_checked_at=self._backend.clock()
            old=np.asarray(self._current_q)
            if np.abs(measured[self._indices]-old[self._indices]).max()>self._tracking_error_limit_rad:
                raise ValueError('tracking_error exceeds configured bound')
            value=sample(t)
            sampled_at=self._backend.clock()
            if value is None:
                if count is not None:
                    raise ValueError('finite trajectory ended before its duration')
                break
            q=np.asarray(value)
            self._validate_target(q)
            if count is None and np.max(np.abs(q[self._indices]-old[self._indices])) > self._max_velocity_rad_s/self.rate_hz+1e-9:
                raise ValueError('online command step exceeds velocity limit')
            previous=measured.copy(); previous[self._indices]=old[self._indices]
            candidate=measured.copy(); candidate[self._indices]=q[self._indices]
            self._check_corridor(previous,candidate)
            validated_at=self._backend.clock()
            self.status['last_validation_s']=validated_at-checked_at
            self.status['last_validation_parts_s']=dict(state=state_checked_at-checked_at,
                sample=sampled_at-state_checked_at,limits_and_corridor=validated_at-sampled_at)
            if validated_at-checked_at>.02:
                raise RuntimeError(f'command validation exceeded 20 ms: {(validated_at-checked_at)*1000:.2f} ms')
            self._backend.sleep_until(deadline)
            woke_at=self._backend.clock()
            self._state()  # lightweight freshness/mode check after waiting
            now=self._backend.clock()
            lateness=max(0.,now-deadline)
            self.status['max_lateness_s']=max(self.status['max_lateness_s'],lateness)
            if lateness>.05 or (index and now-last>.05):
                raise RuntimeError('executor_lateness exceeds 50 ms')
            command=np.zeros(31); command[self._indices]=q[self._indices]
            self._backend.publish(dict(q=command.tolist(),dq=[0.]*31,tau=[0.]*31,
                kp=self._kp.tolist(),kd=self._kd.tolist(),kinematic_modes=[1]*5))
            last=self._backend.clock()
            self._current_q=old.copy()
            self._current_q[self._indices]=q[self._indices]
            self.status['submitted_samples']+=1
            self.trace.append(dict(index=index,t=t,deadline=deadline,published_at=last,
                validation_s=validated_at-checked_at,lateness_s=lateness,
                validation_started_at=checked_at,validation_ended_at=validated_at,
                ready_at=now,publish_call_s=last-now,freshness_check_s=now-woke_at,
                wake_lateness_s=max(0.,woke_at-deadline)))
            # Never issue a catch-up burst of stale samples after an overrun.
            following=max(index+1,int(math.floor((last-started)*self.rate_hz))+1)
            following=min(following,count) if count is not None and index<count else following
            self.status['skipped_samples']+=max(0,following-index-1)
            index=following
        self.status['completed']=True
