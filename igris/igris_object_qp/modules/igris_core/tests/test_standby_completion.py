import threading

import pytest

from igris_core.transport.base import DdsBackendBase


class ScriptedBackend(DdsBackendBase):
    def __init__(self, observations):
        self._observations = iter(observations)
        self._last = None
        self._now = 0.0
        self._lock = threading.RLock()
        self.status_url = 'ws://read-only.test'
        self._low_at = self._robot_at = self._web_at = None

    def clock(self):
        return self._now

    def snapshot(self):
        try:
            self._last = next(self._observations)
        except StopIteration:
            self._now += 0.05
            return dict(self._last['state'])
        self._now = self._last['at']
        self._low_at = self._last.get('low_at', self._now)
        self._robot_at = self._last.get('robot_at', self._now)
        self._web_at = self._last.get('web_at', self._now)
        return dict(self._last['state'])


def observation(at, mode, progress, *, fresh=True, need_home=False,
                low_at=None, robot_at=None, web_at=None):
    item = dict(at=at, state=dict(fresh=fresh, mode=mode,
        home_progress=progress, need_to_go_home=need_home))
    for key, value in (('low_at', low_at), ('robot_at', robot_at),
                       ('web_at', web_at)):
        if value is not None:
            item[key] = value
    return item


def wait(observations, *, after=1.0, timeout=2.0):
    backend = ScriptedBackend(observations)
    backend.wait_walk_standby(after=after, timeout=timeout)
    return backend._now


def test_generic_old_home_100_requires_started_motion_then_stable_completion():
    assert wait([
        observation(1.05, 'HIGH_MOTION_STANDBY', 1),
        observation(1.10, 'HIGH_MOTION_ACTIVE', 1),
        observation(1.20, 'HIGH_MOTION_ACTIVE', .17),
        observation(1.30, 'HIGH_MOTION_STANDBY', 1),
        observation(1.42, 'HIGH_MOTION_STANDBY', 1),
        observation(1.55, 'HIGH_MOTION_STANDBY', 1),
    ]) == 1.55


def test_mixed_mode_progress_ordering_waits_for_coherent_fresh_completion():
    assert wait([
        observation(1.05, 'HIGH_MOTION_STANDBY', 1),
        observation(1.10, 'HIGH_MOTION_ACTIVE', .2),
        observation(1.20, 'HIGH_MOTION_STANDBY', .8),
        observation(1.30, 'HIGH_MOTION_STANDBY', 1, robot_at=.9),
        observation(1.40, 'HIGH_MOTION_STANDBY', 1),
        observation(1.62, 'HIGH_MOTION_STANDBY', 1),
    ]) == 1.62


def test_unstable_completion_restarts_stability_window():
    assert wait([
        observation(1.05, 'HIGH_MOTION_ACTIVE', .2),
        observation(1.10, 'HIGH_MOTION_STANDBY', 1),
        observation(1.25, 'HIGH_MOTION_ACTIVE', .9),
        observation(1.30, 'HIGH_MOTION_STANDBY', 1),
        observation(1.51, 'HIGH_MOTION_STANDBY', 1),
    ]) == 1.51


def test_explicit_walk_standby_requires_post_response_updates_and_stability():
    assert wait([
        observation(1.05, 'WALK_HIGH_MOTION_STANDBY', 1,
                    low_at=.9, robot_at=.9, web_at=.9),
        observation(1.20, 'WALK_HIGH_MOTION_STANDBY', 1),
        observation(1.41, 'WALK_HIGH_MOTION_STANDBY', 1),
    ]) == 1.41


class RacingBackend(ScriptedBackend):
    """Try to publish newer stamps while an older state is being returned."""
    def __init__(self, observations):
        super().__init__(observations)
        self.racer = None
        self.race_attempted = threading.Event()

    def snapshot(self):
        state = super().snapshot()
        if self.racer is None:
            def update_stamps():
                self.race_attempted.set()
                with self._lock:
                    self._low_at = self._robot_at = self._web_at = 1.06
            self.racer = threading.Thread(target=update_stamps)
            self.racer.start()
            assert self.race_attempted.wait(1.)
        return state


def test_new_callback_timestamps_cannot_be_attributed_to_old_progress():
    backend = RacingBackend([
        observation(1.05, 'HIGH_MOTION_STANDBY', .2,
                    low_at=.9, robot_at=.9, web_at=.9),
        observation(1.10, 'HIGH_MOTION_STANDBY', 1),
        observation(1.35, 'HIGH_MOTION_STANDBY', 1),
    ])
    with pytest.raises(RuntimeError, match='WALK_STANDBY completion timeout'):
        backend.wait_walk_standby(after=1., timeout=.5)
    backend.racer.join(1.)


def test_generic_standby_without_start_evidence_times_out():
    with pytest.raises(RuntimeError, match='WALK_STANDBY completion timeout'):
        wait([observation(1.05, 'HIGH_MOTION_STANDBY', 1)], timeout=.3)


def test_stale_observations_never_complete():
    with pytest.raises(RuntimeError, match='WALK_STANDBY completion timeout'):
        wait([observation(1.05, 'WALK_HIGH_MOTION_STANDBY', 1,
                          low_at=.9, robot_at=.9, web_at=.9)], timeout=.3)
