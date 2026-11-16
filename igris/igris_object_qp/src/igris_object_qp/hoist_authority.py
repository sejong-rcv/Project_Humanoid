"""Hoist fault containment without manufacturer-wide Hold/STOP services."""
import copy
import sys
import time

from igris_core import Robot
from igris_core.core.robot import _require_safe


class ArmHoldHoistRobot(Robot):
    def __init__(self, *args, stopped, report, sleep=time.sleep, **kwargs):
        super().__init__(*args, **kwargs)
        if not callable(getattr(self._backend, 'detach_overlay', None)):
            raise TypeError('Hoist backend requires command-free detach_overlay')
        self._safety_stopped = stopped
        self._safety_report = report
        self._safety_sleep = sleep
        self._last_sent_frame = None
        self._send = self._backend.publish

        def publish(frame):
            self._send(frame)
            # Never hold an unvalidated/rejected or unsuccessfully sent target.
            self._last_sent_frame = copy.deepcopy(frame)
        self._backend.publish = publish

    def _service(self, name):
        if name in ('hold', 'stop'):
            raise RuntimeError('Hoist automatic global Hold/STOP is disabled')
        return super()._service(name)

    def _stop_publishing_once(self):
        """Critical exception: no recovery stream and no vendor mode change.

        An exception is not evidence that the previous frame can safely be
        resent. Physical button HOLD and normal/manual shutdown stay separate.
        """
        if self._hold_done:
            return
        # Mark before detaching so a detach error cannot fall back into
        # _hold_once via the outer Robot context manager.
        self._hold_done = True
        self._needs_hold = False
        self._prepared = False
        self._prepared_mode = None
        cause = sys.exc_info()[1]
        detail = '' if cause is None else f'{type(cause).__name__}: {cause}'
        try:
            self._backend.detach_overlay()
        except Exception as exc:
            self._safety_report('SENDER_DETACH_FAILED', f'{detail}; {exc}')
            raise
        self._safety_report('SENDER_DETACHED_NO_GLOBAL_HOLD', detail)

    def _hold_once(self):
        if self._hold_done:
            return
        self._hold_done = True
        self._needs_hold = False
        self._prepared = False
        self._prepared_mode = None
        cause = sys.exc_info()[1]
        detail = '' if cause is None else f'{type(cause).__name__}: {cause}'
        unavailable = False
        try:
            if self._last_sent_frame is not None and not self._safety_stopped():
                frame = copy.deepcopy(self._last_sent_frame)
                for axis in range(15, 29):
                    frame['dq'][axis] = 0.
                # Non-arm q/dq/tau/kp/kd and coordinate modes stay unchanged.
                first = True
                while not self._safety_stopped():
                    state = self._backend.snapshot()
                    # A configured telemetry warning is not sufficient to start
                    # blind recovery streaming after another failure.
                    if state.get('fresh') is not True:
                        raise RuntimeError('fresh telemetry unavailable for arm HOLD')
                    _require_safe(state, mode='LOW', profile=self._execution_profile)
                    self._send(copy.deepcopy(frame))
                    if first:
                        self._safety_report('ARM_SAFETY_HOLD', detail)
                        first = False
                    self._safety_sleep(.01)
        except Exception as exc:
            unavailable = True
            self._safety_report('ARM_HOLD_UNAVAILABLE',
                                f'{detail}; {type(exc).__name__}: {exc}')
        finally:
            # No fallback to vendor Joint Hold, even if detachment fails.
            self._backend.detach_overlay()
            if not unavailable:
                self._safety_report('SENDER_DETACHED_NO_GLOBAL_HOLD', detail)
