"""Fault attribution without DDS connections, publishers, or robot commands."""
import threading
from types import SimpleNamespace

import pytest

from igris_core.core.robot import _require_safe
from igris_core.transport.base import DdsBackendBase
from igris_core.transport.cyclone.backend import _CycloneSubscription


def lowstate(sequence=1):
    return SimpleNamespace(
        header=SimpleNamespace(seq=sequence, sec=1, nanosec=1),
        joint_state=[SimpleNamespace(q=0., dq=0.) for _ in range(31)],
    )


def test_duplicate_receipt_is_visible_without_refreshing_accepted_state():
    now = [100.]
    backend = DdsBackendBase(
        lowstate_stale_policy='warn', status_url='ws://unused.invalid',
        robotstate_stale_after_s=2., status_stale_after_s=2.,
    )
    backend.clock = lambda: now[0]
    backend._on_lowstate(lowstate())
    now[0] = 102.007864255
    backend._on_lowstate(lowstate())
    backend._robot_at = now[0] - .074112253
    backend._web_at = now[0] - .011852373
    state = backend.snapshot()
    health = state['lowstate_diagnostics']
    assert health['callback_count'] == 2
    assert health['accepted_count'] == 1
    assert health['duplicate_header_count'] == 1
    assert health['callback_age_s'] == 0.
    assert state['ages_s']['lowstate'] == pytest.approx(2.007864255)
    assert not state['fresh'] and not state['lowstate_stale_warning_only']
    with pytest.raises(RuntimeError, match='fresh telemetry required') as rejected:
        _require_safe(state)
    frozen = rejected.value.telemetry_diagnostics
    assert frozen['lowstate']['duplicate_header_count'] == 1
    state['lowstate_diagnostics']['duplicate_header_count'] = 99
    assert frozen['lowstate']['duplicate_header_count'] == 1


def test_distinct_header_updates_the_same_control_snapshot():
    backend = DdsBackendBase()
    backend.clock = lambda: 100.
    backend._on_lowstate(lowstate(1))
    backend._on_lowstate(lowstate(2))
    health = backend.snapshot()['lowstate_diagnostics']
    assert health['callback_count'] == health['accepted_count'] == 2
    assert health['duplicate_header_count'] == 0
    assert health['last_received_header'] == health['last_accepted_header'] == (2, 1, 1)


def subscription(reader, callback, on_error=None):
    api = SimpleNamespace(
        Topic=lambda *args: object(), Subscriber=lambda *args: object(),
        DataReader=lambda *args, **kwargs: reader, duration=lambda **kwargs: 0,
    )
    return _CycloneSubscription(api, object(), 'igris_c_TEST/rt/lowstate',
                               object, None, callback, on_error)


class OneSample:
    def take_iter(self, **kwargs):
        yield lowstate()


def test_callback_exception_is_logged_and_retained(caplog):
    errors = []
    def callback(_sample):
        raise ValueError('synthetic callback failure')
    reader = subscription(OneSample(), callback, errors.append)
    reader._run()
    health = reader.diagnostics()
    assert health['phase'] == 'failed' and health['error_phase'] == 'callback'
    assert health['received_count'] == 1 and health['error_type'] == 'ValueError'
    assert health['error'] == 'synthetic callback failure'
    assert errors == [reader.error]
    assert 'topic=igris_c_TEST/rt/lowstate phase=callback received=1' in caplog.text


def test_reader_exception_is_distinct_from_callback_exception():
    class BrokenReader:
        def take_iter(self, **kwargs):
            raise OSError('synthetic reader failure')
    reader = subscription(BrokenReader(), lambda sample: None)
    reader._run()
    health = reader.diagnostics()
    assert health['error_phase'] == 'waiting_for_sample'
    assert health['error_type'] == 'OSError' and health['received_count'] == 0


def test_empty_reader_cycles_cache_dds_status_without_control_thread_queries():
    from ctypes import Structure, c_int
    class Matched(Structure):
        _fields_ = [('current_count', c_int)]
    class EmptyReader:
        def __init__(self):
            self.calls = 0
        def take_iter(self, **kwargs):
            self.calls += 1
            if self.calls == 3:
                reader._stop.set()
            return iter(())
        def get_subscription_matched_status(self):
            return Matched(1)
        def get_sample_lost_status(self):
            raise RuntimeError('synthetic status getter error')
    source = EmptyReader()
    reader = subscription(source, lambda sample: None)
    reader._run()
    health = reader.diagnostics()
    assert health['received_count'] == 0 and health['take_iter_cycles'] == 3
    assert health['timeout_count'] == 2
    assert health['last_timeout_dds_status']['matched']['current_count'] == 1
    assert health['last_timeout_dds_status']['lost']['diagnostic_error'] == 'synthetic status getter error'
    assert health['error'] is None


def test_in_progress_callback_is_observable_without_waiting_for_it():
    entered = threading.Event()
    release = threading.Event()
    def callback(_sample):
        entered.set()
        release.wait(2.)
        reader._stop.set()
    reader = subscription(OneSample(), callback)
    reader.start()
    try:
        assert entered.wait(1.)
        health = reader.diagnostics()
        assert health['thread_alive'] and health['phase'] == 'callback'
        assert health['callback_in_progress_s'] >= 0.
        assert health['error'] is None
    finally:
        release.set()
        reader.stop()
    assert reader.diagnostics()['last_callback_duration_s'] >= 0.
