"""Torque service -> HOME arrival -> low-level mode confirmation.

This gate does not validate trajectories, balance, motor health or collision.
Fault means no further startup commands; it does not mean the robot stopped.
"""
from dataclasses import dataclass
from collections import deque
from enum import Enum
import math
import time


class StartupError(RuntimeError):
    pass


class Phase(str, Enum):
    NEW = 'NEW'
    WAIT_TORQUE_FEEDBACK = 'WAIT_TORQUE_FEEDBACK'
    WAIT_HIGH = 'WAIT_HIGH'
    WAIT_HOME = 'WAIT_HOME'
    WAIT_LOW = 'WAIT_LOW'
    LOW_CONFIRMED = 'LOW_CONFIRMED'
    FAULT = 'FAULT'


@dataclass(frozen=True)
class Feedback:
    low_received_s: float
    robot_received_s: float
    q: tuple[float, ...]  # LowState.joint_state(), SDK order, PJS radians
    dq: tuple[float, ...]
    mode: str
    environment: str
    last_motion_active_s: float | None = None


class Startup:
    def __init__(self, services, home_q, *, expected_environment='ROBOT_ENV_REAL',
                 clock=time.monotonic, emit=None, max_age_s=.25,
                 home_tolerance_rad=.03, stationary_rad_s=.02,
                 settle_s=1., stage_timeout_s=60.):
        self.home_q = None if home_q is None else tuple(float(v) for v in home_q)
        if self.home_q is not None and (len(self.home_q) != 31 or not all(map(math.isfinite, self.home_q))):
            raise ValueError('HOME reference must contain 31 finite PJS joint values')
        settings = (max_age_s, home_tolerance_rad, stationary_rad_s, settle_s, stage_timeout_s)
        if any(not math.isfinite(v) or v <= 0 for v in settings):
            raise ValueError('Thresholds must be finite and positive')
        if expected_environment not in ('ROBOT_ENV_REAL', 'ROBOT_ENV_SIM'):
            raise ValueError('Expected robot environment must be explicit REAL or SIM')
        self.services, self.clock = services, clock
        self.expected_environment = expected_environment
        self.emit = emit or (lambda record: None)
        self.max_age_s, self.home_tolerance_rad = max_age_s, home_tolerance_rad
        self.stationary_rad_s, self.settle_s = stationary_rad_s, settle_s
        self.stage_timeout_s = stage_timeout_s
        self.phase = Phase.NEW
        self.ack_s = None
        self.settled_since = None
        self.last_sample_s = None
        self.home_samples = deque()
        self.home_q_measured = None
        self.request_s = None
        self.home_from_stop = False
        self.events = []

    def _event(self, event, **details):
        record = dict(monotonic_s=self.clock(), phase=self.phase.value, event=event, **details)
        self.events.append(record)
        self.emit(record)

    def _fail(self, reason):
        self.phase = Phase.FAULT
        self._event('FAULT_NO_FURTHER_STARTUP_COMMANDS', reason=reason,
                    physical_stop_confirmed=False)
        raise StartupError(reason)

    def _check_feedback(self, feedback):
        if self.phase == Phase.FAULT:
            raise StartupError('Startup is fault-locked; inspect the robot before a new session')
        if feedback is None:
            self._fail('Missing LowState/RobotState')
        now = self.clock()
        for label, stamp in (('LowState', feedback.low_received_s),
                             ('RobotState', feedback.robot_received_s)):
            if not math.isfinite(stamp) or not 0 <= now - stamp <= self.max_age_s:
                self._fail(f'{label} stale or invalid receive timestamp')
        if (len(feedback.q) != 31 or len(feedback.dq) != 31 or
                not all(math.isfinite(v) for v in (*feedback.q, *feedback.dq))):
            self._fail('Invalid PJS joint feedback')
        if feedback.environment != self.expected_environment:
            self._fail('Robot environment mismatch')

    def _request(self, action, phase):
        self.request_s = self.clock()
        self._event('SERVICE_REQUEST', action=action)
        try:
            # Adapter must raise unless SDK ServiceResponse.success() is true.
            self.services.call(action)
        except Exception as exc:
            self._fail(f'{action}: {exc}')
        self.phase = phase
        self.ack_s = self.clock()
        self.settled_since = None
        self.last_sample_s = None
        self._event('SERVICE_ACK', action=action, motion_completion=False)

    def begin(self, feedback):
        if self.phase != Phase.NEW:
            raise StartupError('begin() is one-shot; no automatic retries')
        self._check_feedback(feedback)
        if feedback.mode not in ('ROBOT_STATE_NOT_READY', 'ROBOT_STATE_IDLE', 'ROBOT_STATE_STOP',
                                 'ROBOT_STATE_HIGH_MOTION_STANDBY'):
            self._fail('Initial robot control state is already active')
        self._request('TORQUE_ON', Phase.WAIT_TORQUE_FEEDBACK)

    def tick(self, feedback):
        if self.phase == Phase.NEW:
            raise StartupError('Call begin() first')
        self._check_feedback(feedback)
        if self.phase == Phase.LOW_CONFIRMED:
            if feedback.mode != 'ROBOT_STATE_LOW':
                self._fail('Low-level mode was lost')
            return self.phase
        if self.clock() - self.ack_s > self.stage_timeout_s:
            self._fail(f'{self.phase.value} timed out')
        # An ACK cannot be followed by a state sample received before that ACK.
        if min(feedback.low_received_s, feedback.robot_received_s) <= self.ack_s:
            return self.phase
        if self.phase == Phase.WAIT_TORQUE_FEEDBACK:
            if feedback.mode == 'ROBOT_STATE_IDLE':
                self._event('POST_TORQUE_IDLE_OBSERVED', torque_status_bits_decoded=False)
                self._request('HIGH_LEVEL', Phase.WAIT_HIGH)
            elif feedback.mode in ('ROBOT_STATE_HIGH_MOTION_STANDBY', 'ROBOT_STATE_STOP'):
                # SDK README: STOP blocks mode switching; HOME is its recovery preset.
                self.home_from_stop = feedback.mode == 'ROBOT_STATE_STOP'
                self._request('HOME', Phase.WAIT_HOME)
            elif feedback.mode != 'ROBOT_STATE_NOT_READY':
                self._fail('Unexpected state after Torque ON')
        elif self.phase == Phase.WAIT_HIGH:
            if feedback.mode == 'ROBOT_STATE_HIGH_MOTION_STANDBY':
                self._request('HOME', Phase.WAIT_HOME)
            elif feedback.mode != 'ROBOT_STATE_IDLE':
                self._fail('Unexpected state while preparing high-level HOME mode')
        elif self.phase == Phase.WAIT_HOME:
            if (self.home_from_stop and feedback.mode == 'ROBOT_STATE_STOP' and
                    (feedback.last_motion_active_s is None or feedback.last_motion_active_s <= self.request_s)):
                return self.phase
            if feedback.mode not in ('ROBOT_STATE_IDLE', 'ROBOT_STATE_HIGH_MOTION_ACTIVE',
                                     'ROBOT_STATE_HIGH_MOTION_STANDBY'):
                self._fail('HOME interrupted or unexpected control state')
            error = (None if self.home_q is None else
                     max(abs(q - ref) for q, ref in zip(feedback.q, self.home_q)))
            speed = max(abs(v) for v in feedback.dq)
            active_seen = (feedback.last_motion_active_s is not None and
                           self.request_s < feedback.last_motion_active_s <= feedback.robot_received_s)
            ready = (feedback.mode == 'ROBOT_STATE_HIGH_MOTION_STANDBY' and
                     (active_seen if error is None else error <= self.home_tolerance_rad) and
                     speed <= self.stationary_rad_s)
            sample_s = feedback.low_received_s
            if not ready:
                self.settled_since = None
                self.home_samples.clear()
            elif self.last_sample_s is None or sample_s > self.last_sample_s:
                if (self.last_sample_s is not None and
                        sample_s - self.last_sample_s > self.max_age_s):
                    self.settled_since = None
                    self.home_samples.clear()
                if self.settled_since is None:
                    self.settled_since = sample_s
                self.home_samples.append((sample_s, feedback.q))
                while len(self.home_samples) > 1 and self.home_samples[1][0] <= sample_s - self.settle_s:
                    self.home_samples.popleft()
                span = max(max(qs) - min(qs) for qs in zip(*(q for _, q in self.home_samples)))
                if sample_s - self.home_samples[0][0] >= self.settle_s and span <= .005:
                    self.home_q_measured = tuple(feedback.q)
                    self._event('HOME_SETTLED', max_error_rad=error, max_speed_rad_s=speed,
                                max_span_rad=span, q_pjs=list(self.home_q_measured),
                                reference='measured_after_preset' if error is None else 'supplied_reference')
                    self._request('LOW_LEVEL', Phase.WAIT_LOW)
            self.last_sample_s = sample_s
        elif self.phase == Phase.WAIT_LOW:
            if feedback.mode == 'ROBOT_STATE_LOW':
                self.phase = Phase.LOW_CONFIRMED
                self._event('LOW_LEVEL_CONFIRMED', trajectory_execution_validated=False)
            elif feedback.mode != 'ROBOT_STATE_HIGH_MOTION_STANDBY':
                self._fail('Unexpected state while switching to low-level mode')
        return self.phase

    def require_low_level(self, feedback):
        self.tick(feedback)
        if self.phase != Phase.LOW_CONFIRMED:
            raise StartupError('Low-level mode has not been confirmed')
