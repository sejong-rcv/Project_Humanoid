"""Restricted WALK_LOW lifecycle: vendor owns all mode and lower-body control.

Only explicit prepare_walk_sequence may send HOME/standby. Generic
initialization, torque, STOP, Joint Hold and ordinary LOW remain forbidden.
Cleanup detaches the local publisher even when policy telemetry is unavailable;
it never claims that the manufacturer policy successfully resumed.
"""
import time
from igris_core import Robot
from igris_core.core.robot import _normalise_owned_joints, _require_safe
from .walk_low_session import walk_standby_state_ready


class PolicyOwnedWalkRobot(Robot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not callable(getattr(self._backend, 'detach_overlay', None)):
            raise TypeError('WALK_LOW backend must support command-free detach_overlay')

    def _service(self, name):
        raise RuntimeError(f'Policy-owned WALK_LOW forbids robot service: {name}')

    def initialize(self):
        raise RuntimeError('Initialize/HOME belongs to the manufacturer console')

    def attach_low(self):
        raise RuntimeError('LOW/hoist attachment forbidden in policy-owned WALK_LOW')

    def enter_low_current(self):
        raise RuntimeError('LOW transition forbidden in policy-owned WALK_LOW')

    def prepare_walk_sequence(self, *, stopped=lambda: False, report=lambda status: None,
                              enable_walk=False, on_home=None):
        """HOME -> WALK STANDBY, then observe manufacturer-enabled WALK_LOW.

        Power/motor initialization and torque ON must already be established.
        Cancellation stops advancing the sequence, not the manufacturer's motion.
        """
        if not self._connected or self._prepared:
            raise RuntimeError('Connected, unprepared Robot required')
        allowed = ('NOT_READY','IDLE','STOP','HIGH_MOTION_STANDBY','WALK_HIGH_MOTION_STANDBY')
        def check():
            state = self._backend.snapshot()
            _require_safe(state, profile=self._execution_profile)
            if state.get('mode') not in allowed:
                raise RuntimeError('HOME preparation requires an inactive walking policy')
            return state
        check()
        if stopped():
            return False
        self._backend.require_quiet(3)
        state = check()
        if enable_walk and not self._home_confirmed(state):
            raise RuntimeError('Explicit Walk LowCmd requires completed HOME; initialize separately')
        self._needs_hold = True
        self._hold_done = False
        try:
            if stopped():
                return False
            if not self._home_confirmed(state):
                report('HOMING')
                response_at = self._backend.command('home')
                self._backend.wait_home(after=response_at)
            else:
                report('HOME_ALREADY_CONFIRMED')
            if on_home is not None:
                on_home(self._backend.snapshot())
            if stopped():
                return False
            check()
            report('ENTERING_WALK_STANDBY')
            response_at = self._backend.command('standby')
            self._backend.wait_walk_standby(after=response_at)
            if stopped():
                return False
            if enable_walk:
                report('ENTERING_WALK_LOW')
                self._backend.command('walk')
                self._backend.wait_walk_low(2)
            report('WAIT_MANUFACTURER_WALK_LOW')
            while not stopped():
                state = self._backend.snapshot()
                if state.get('fresh') and state.get('mode') == 'WALK_LOW':
                    self.prepare(mode='walk_low')
                    return not stopped()
                time.sleep(.05)
            return False
        except BaseException:
            self._hold_once()
            raise

    def prepare(self, *, mode='walk_low'):
        if not self._connected:
            raise RuntimeError('Robot context is not connected')
        if mode != 'walk_low' or self.status().get('mode') != 'WALK_LOW':
            raise RuntimeError('Start WALK_LOW in the manufacturer console; attach only')
        # Do not use Robot.prepare: a mode change between two snapshots could
        # take its HOME/standby branch. This attach path has no service calls.
        self._needs_hold = True
        self._hold_done = False
        try:
            self._backend.wait_walk_low(2)
            _require_safe(self._backend.snapshot(), mode='WALK_LOW',
                          profile=self._execution_profile, allow_other_writer=True)
        except BaseException:
            self._hold_once()
            raise
        self._prepared = True
        self._prepared_mode = 'walk_low'
        return self.status()

    def activate_from_standby(self, *, standby_completed=False):
        """Explicit WALK_LOW button after a separately completed standby preset."""
        if not self._connected or self._prepared:
            raise RuntimeError('Connected, unprepared robot required')
        def check():
            state=self._backend.snapshot()
            _require_safe(state, profile=self._execution_profile)
            if not walk_standby_state_ready(state,standby_completed=standby_completed):
                raise RuntimeError('Complete Walk Standby preset first')
        check()
        self._backend.require_quiet(3)
        check()
        self._needs_hold=True; self._hold_done=False
        try:
            self._backend.command('walk')
            self._backend.wait_walk_low(2)
            return self.prepare(mode='walk_low')
        except BaseException:
            self._hold_once()
            raise

    def motion(self, **kwargs):
        owned = set(_normalise_owned_joints(kwargs.get('owned_joints'), default=('arms',)))
        if not owned or not owned <= {0, 1, 2, *range(15, 29)}:
            raise ValueError('WALK_LOW permits arms and waist only')
        if kwargs.get('hoist_leg_hold', False):
            raise ValueError('Leg Hold forbidden in policy-owned WALK_LOW')
        if kwargs.get('exit_policy', 'release_overlay') != 'release_overlay':
            raise ValueError('Joint Hold exit forbidden in policy-owned WALK_LOW')
        kwargs['owned_joints'] = sorted(owned)
        kwargs['exit_policy'] = 'release_overlay'
        kwargs.setdefault('initial_position_source', 'measured')
        motion = super().motion(**kwargs)
        # Manufacturer replaces gait axes internally. Use ordinary LowCmd
        # composition, never copy an externally observed policy command.
        motion._manufacturer_internal_walk = True
        return motion

    def _hold_once(self):
        # Called by outer context cleanup AND preparation error paths.
        # Clear flags before cleanup so detach failure cannot cause Hold retry.
        if self._hold_done:
            return
        self._hold_done = True
        self._needs_hold = False
        self._prepared = False
        self._prepared_mode = None
        self._backend.detach_overlay()

    def _release_walk_low_overlay_once(self):
        self._hold_once()
