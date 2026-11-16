"""CPU-only observation regressions; no transport connection or simulator."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import time

import pytest

from igris_core import Robot
from igris_core.transport import base
from igris_core.core.motion import Motion

spec = importlib.util.spec_from_file_location('load_fake_backend', Path(__file__).with_name('test_robot.py'))
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def test_raw_snapshot_missing_fields_staleness_and_web_separation(monkeypatch):
    backend = base.DdsBackendBase()
    backend.clock = lambda: 100.
    backend._web = dict(command=dict(kp=[999.] * 31, kd=[888.] * 31))
    item = NS(q=1., dq=.2, tau_est=30., temperature=42, status=0)
    low = NS(joint_state=[item, NS()], motor_state=[item, NS()], header=NS(seq=2))
    backend._on_lowstate(low)
    assert 'load_observation' not in backend.snapshot()
    backend.load_observation_enabled = True
    backend._on_lowstate(NS(joint_state=low.joint_state, motor_state=low.motor_state, header=NS(seq=3)))
    backend.clock = lambda: 101.
    state = backend.snapshot()
    raw = state['load_observation']
    assert raw['age_at_snapshot_s'] == 1. and raw['receive_monotonic_s'] == 100.
    assert isinstance(raw['host_receive_monotonic_ns'], int)
    assert raw['joint_states'][0]['temperature'] == 42
    for channel in ('joint_states', 'motor_states'):
        assert raw[channel][1] == dict(index=1, id=None, q=None, dq=None,
                                      tau_est=None, temperature=None, status_bits=None)
    assert not state['fresh'] and 'kp' not in raw
    original = backend._low
    extract = base._lowstate_data
    def changing_callback(message, **kwargs):
        backend._low = NS(joint_state=[NS(q=99.)])
        assert message is original
        return extract(message, **kwargs)
    monkeypatch.setattr(base, '_lowstate_data', changing_callback)
    assert backend.snapshot()['load_observation']['joint_states'][0]['q'] == 1.
    def broken(message, **kwargs):
        raise RuntimeError('extraction fault')
    monkeypatch.setattr(base, '_lowstate_data', broken)
    assert backend.snapshot()['load_observation']['capture_error'] == 'RuntimeError'


@pytest.mark.parametrize('enabled', [False, True])
def test_passive_recorder_joint_schema_is_unchanged(enabled):
    backend = base.DdsBackendBase()
    assert backend.load_observation_enabled is False
    backend.load_observation_enabled = enabled
    recorded = []
    backend._recorder = NS(record=recorded.append)
    item = NS(q=1., dq=.2, tau_est=30., temperature=42, status=0)
    low = NS(joint_state=[item, NS()], motor_state=[item], header=NS(seq=1))
    backend._on_lowstate(low)
    data = recorded[0]['data']
    assert data == base._lowstate_data(low)
    assert all(set(joint) == {'index', 'id', 'q', 'dq', 'tau_est', 'status_bits'}
               for joint in data['joint_states'])
    assert data['motor_states'][0]['temperature'] == 42
    state = backend.snapshot()
    if enabled:
        assert state['load_observation']['joint_states'][0]['temperature'] == 42
        assert state['load_observation']['joint_states'][1]['temperature'] is None
    else:
        assert 'load_observation' not in state


@pytest.mark.parametrize('fault', [KeyboardInterrupt, SystemExit, GeneratorExit])
@pytest.mark.parametrize('stage', ['capture', 'callback'])
def test_motion_observation_preserves_interrupts(fault, stage):
    motion = Motion.__new__(Motion)
    motion._load_observation_sequence = motion.load_observation_errors = 0
    interrupt = fault('manual interruption')
    class InterruptedCopy:
        def __deepcopy__(self, memo): raise interrupt
    def interrupted_callback(record): raise interrupt
    with pytest.raises(fault) as raised:
        if stage == 'capture':
            motion._capture_load_observation({}, {'load_observation': InterruptedCopy()})
        else:
            motion._deliver_load_observation(interrupted_callback, {}, None, None)
    assert raised.value is interrupt
    assert motion.load_observation_errors == 0


@pytest.mark.parametrize('fault', [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_optional_raw_snapshot_preserves_interrupts(monkeypatch, fault):
    backend = base.DdsBackendBase()
    backend.load_observation_enabled = True
    interrupt = fault('manual interruption')
    def interrupted_extract(*args, **kwargs): raise interrupt
    monkeypatch.setattr(base, '_lowstate_data', interrupted_extract)
    with pytest.raises(fault) as raised:
        backend.snapshot()
    assert raised.value is interrupt


def run(observer=None, *, stale=False, fail=False, capture_fault=False):
    backend = fixture.FakeBackend()
    backend.current['load_observation'] = dict(source='raw_dds_lowstate', receive_monotonic_s=99.99,
        age_at_snapshot_s=.01, joint_states=[dict(index=17, q=-.1, tau_est=30., status_bits=0)],
        motor_states=[dict(index=17, q=-.1, tau_est=30., status_bits=0)])
    if capture_fault:
        class Uncopyable:
            def __deepcopy__(self, memo): raise RuntimeError('capture fault')
        backend.current['load_observation'] = Uncopyable()
    attempted = []
    publish = backend.publish
    def publishing(command):
        attempted.append(copy.deepcopy(command))
        if isinstance(fail, BaseException):
            raise fail
        if fail:
            raise RuntimeError('test publish failure')
        publish(command)
    backend.publish = publishing
    failure = None
    with Robot(backend=backend, minimum_motion_duration_s=.01) as robot:
        robot.attach_low()
        try:
            with robot.motion(gains={'left_shoulder_yaw': {'kp': 12., 'kd': .9}}) as motion:
                motion.set_load_observer(observer)
                motion._load_observation_context = dict(source_mode='TOW3')
                if stale:
                    backend.stale_after = 1
                motion.servo({'left_shoulder_yaw': .001}, duration=.03, interpolation='linear')
        except RuntimeError as exc:
            failure = str(exc)
    return backend, motion, attempted, failure


def test_exact_final_commands_gains_cadence_and_detached_observer():
    records = []
    off, off_motion, off_attempts, _ = run()
    def observer(record):
        records.append(copy.deepcopy(record))
        record['command']['q'][17] = 999.
        record['raw_state']['joint_states'][0]['q'] = 999.
        record['context']['source_mode'] = 'QP'
    on, on_motion, on_attempts, error = run(observer)
    assert error is None
    assert off.published == on.published == off_attempts == on_attempts
    assert off.events == on.events and off.holds == on.holds
    assert off.now == on.now and off_motion.trace == on_motion.trace
    assert off_motion._current_q == on_motion._current_q
    assert len(records) == len(on.published)
    for record, command in zip(records, on.published):
        assert record['command'] == command
        assert set(command) == {'q', 'dq', 'tau', 'kp', 'kd', 'kinematic_modes'}
        assert record['publication']['success'] is True
        assert record['raw_state']['age_at_prepublication_s'] > 0
    assert on.current['load_observation']['joint_states'][0]['q'] == -.1
    assert records[0]['command']['kp'][17] == 12. != on.current['kp'][17]


def test_capture_fault_does_not_change_motion():
    off, off_m, _, _ = run()
    records = []
    on, on_m, _, error = run(records.append, capture_fault=True)
    assert error is None and not records
    assert off.published == on.published and off_m.trace == on_m.trace
    assert off_m._current_q == on_m._current_q
    assert on_m.load_observation_errors == len(on.published)


def test_callback_age_is_not_hidden_by_recorder_acceptance_delay():
    motion = Motion.__new__(Motion)
    motion._backend = NS(clock=lambda: 100.01)
    motion._load_observation_sequence = motion.load_observation_errors = 0
    motion._load_observation_context = None
    motion._owned_axes = {17, 24}
    motion._active_mode = 'LOW'
    received_ns = time.monotonic_ns() - 2_000_000_000
    record = motion._capture_load_observation({'q': [1.] * 31}, dict(
        load_observation=dict(receive_monotonic_s=100., host_receive_monotonic_ns=received_ns)))
    assert record['raw_state']['accepted_age_at_prepublication_s'] == pytest.approx(.01)
    assert record['raw_state']['age_at_prepublication_s'] >= 2.
    assert record['raw_state']['age_at_prepublication_s'] == (record['prepublication_monotonic_ns'] - received_ns) / 1e9


def test_observer_fault_never_aborts_or_changes_safety():
    def broken(record):
        raise RuntimeError('observer failed')
    for stale in (False, True):
        off, off_m, _, off_error = run(stale=stale)
        on, on_m, _, on_error = run(broken, stale=stale)
        assert off.published == on.published and off.events == on.events
        assert off_error == on_error
        assert off_m.trace == on_m.trace and off_m._current_q == on_m._current_q
        assert on_m.load_observation_errors == len(on.published)


def test_publish_failure_is_recorded_and_original_failure_propagates():
    records = []
    off, off_m, off_attempts, off_error = run(fail=True)
    on, on_m, on_attempts, on_error = run(records.append, fail=True)
    assert off_error == on_error == 'test publish failure'
    assert off_attempts == on_attempts and off.events == on.events
    assert not on.published and not on_m.trace
    assert on_m._current_q == off_m._current_q
    assert records[0]['command'] == on_attempts[0]
    assert records[0]['publication']['success'] is False
    assert records[0]['publication']['error_type'] == 'RuntimeError'


@pytest.mark.parametrize('fault', [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_publish_interrupt_is_logged_and_original_propagates(fault):
    records = []
    interrupt = fault('manual interruption during publish')
    with pytest.raises(fault) as raised:
        run(records.append, fail=interrupt)
    assert raised.value is interrupt
    assert len(records) == 1
    assert records[0]['publication']['success'] is False
    assert records[0]['publication']['error_type'] == fault.__name__
