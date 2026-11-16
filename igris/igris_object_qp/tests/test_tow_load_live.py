"""Focused CPU tests for logging/assessment, never connecting to a robot."""
from copy import deepcopy
import json
import threading

import pytest

from igris_object_qp.tow_load_live import (
    LiveLoadObserver, assess_record, observe_from_environment,
)
from igris_object_qp.tow_load_shadow import ExploratoryBand


def record(sequence=1, q=1.):
    states = [dict(index=i, q=0., dq=0., tau_est=30., temperature=40., status_bits=0)
              for i in range(15, 29)]
    return dict(sequence=sequence, command=dict(q=[q]*31, kp=[100.]*31, kd=[1.]*31,
        dq=[0.]*31, tau=[0.]*31, kinematic_modes=[1]*5),
        context=dict(source='send_handover_target', source_mode='TOW3', normal_tow3=True,
                     status='TRACKING', input_fresh=True),
        owned_axes=list(range(15, 29)), active_mode='LOW', robot_mode='LOW', other_writer=False,
        raw_state=dict(source='raw_dds_lowstate', age_at_prepublication_s=.01,
                       joint_states=states, motor_states=deepcopy(states)),
        publication=dict(success=True))


def assess(current, previous):
    return assess_record(current, previous, ExploratoryBand(10., 20.), .1)


@pytest.mark.parametrize('candidate,reason', [(1., 'high_load_hold_not_relieved'),
    (.99, 'same_sign_unloading_proxy'), (1.01, 'excessive_load_worsening_blocked')])
def test_support_hold_unloading_and_worsening_only_shadow(candidate, reason):
    prior, current = record(), record(2, candidate)
    before = deepcopy((prior, current))
    result = assess(current, prior)
    assert result['17']['reason'] == result['24']['reason'] == reason
    assert result['17']['eligible'] is True
    assert result['17']['proposed_reference'] == (1. if candidate >= 1. else candidate)
    assert (prior, current) == before
    for i in (20, 21, 27, 28):
        assert result[str(i)]['reason'] == 'coupled_pjs_unassessed'
        assert not result[str(i)]['eligible']
    assert result['15']['reason'] == 'outside_initial_shoulder_yaw_scope'


@pytest.mark.parametrize('change,reason', [
    ({'context': None}, 'non_normal_tow3_or_unknown_source'),
    ({'owned_axes': []}, 'ownership_unknown_or_unowned'),
    ({'other_writer': None}, 'ownership_unknown_or_other_writer'),
    ({'sequence': 4}, 'observation_gap'),
    ({'publication': {'success': False}}, 'publication_failed'),
    ({'raw_state': None}, 'raw_state_missing_or_capture_error'),
])
def test_missing_ownership_publish_loss_and_unknown_source(change, reason):
    current = record(2)
    current.update(change)
    assert assess(current, record())['17']['reason'] == reason


@pytest.mark.parametrize('mode', ['QP', 'READY', 'unknown', 'TOW3'])
def test_modes_and_transitions_never_silently_assessed(mode):
    prior, current = record(), record(2)
    current['context']['source_mode'] = mode
    if mode == 'TOW3':
        current['context']['normal_tow3'] = False
        current['context']['status'] = 'BLENDING'
    assert not assess(current, prior)['17']['eligible']
    # First normal command after any excluded interval remains unassessed.
    assert assess(record(3), current)['17']['reason'] == 'source_transition_or_failed_previous_publication'


def test_stale_missing_status_and_actual_command_terms():
    prior, current = record(), record(2)
    current['raw_state']['age_at_prepublication_s'] = .2
    assert assess(current, prior)['17']['reason'] == 'stale_state'
    current['raw_state']['age_at_prepublication_s'] = .01
    current['raw_state']['motor_states'][2]['status_bits'] = None
    assert assess(current, prior)['17']['reason'] == 'status_unknown_or_nonzero'
    current['raw_state']['motor_states'][2]['status_bits'] = 0
    current['command']['kp'][17] = 12.
    assert assess(current, prior)['17']['reason'] == 'command_terms_changed'
    prior['command']['kp'][17] = 12.
    current['command']['q'][17] = 1.01
    assert assess(current, prior)['17']['nominal_delta_tau_direction_proxy'] == pytest.approx(.12)
    assert assess(current, None)['17']['reason'] == 'no_previous_published_reference'


def test_proposed_reference_is_never_next_interval_baseline():
    first, second, third = record(), record(2, 1.01), record(3, 1.02)
    assert assess(second, first)['17']['proposed_reference'] == 1.
    result = assess(third, second)['17']
    assert result['proposed_reference'] == 1.01
    assert result['candidate_delta'] == pytest.approx(.01)


def test_prior_unknown_ownership_and_unknown_modes_exclude_interval():
    previous, current = record(), record(2)
    previous['other_writer'] = None
    assert assess(current, previous)['17']['reason'] == 'previous_ownership_unknown_or_other_writer'
    previous['other_writer'] = False
    previous['command']['kinematic_modes'] = current['command']['kinematic_modes'] = [None]*5
    assert assess(current, previous)['17']['reason'] == 'kinematic_modes_missing'


def test_nonblocking_full_contention_and_closed_are_counted(tmp_path, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(LiveLoadObserver, '_run', lambda self: release.wait(2.))
    sink = LiveLoadObserver(tmp_path/'unused.jsonl', capacity=1)
    try:
        assert sink(record())
        assert not sink(record(2))
        with sink._lock:
            assert not sink(record(3))
        sink.close()
        assert not sink(record(4))
        assert sink.health['enqueued'] == sink.health['dropped_full'] == 1
        assert sink.health['dropped_contention'] == sink.health['dropped_closed'] == 1
        assert len(sink._queue) == 1
    finally:
        release.set()
        sink.close(timeout=2.)


def test_full_queue_keeps_fake_backend_commands_cadence_and_authority(tmp_path, monkeypatch):
    from igris_core import Robot
    from test_hoist_session import fixture_backend
    release = threading.Event()
    monkeypatch.setattr(LiveLoadObserver, '_run', lambda self: release.wait(2.))
    sink = LiveLoadObserver(tmp_path/'full.jsonl', capacity=1)
    def run(observer):
        backend = fixture_backend()
        with Robot(backend=backend, minimum_motion_duration_s=.01) as robot:
            robot.attach_low()
            with robot.motion() as motion:
                motion.set_load_observer(observer)
                motion.servo({'left_shoulder_yaw': .001}, duration=.03, interpolation='linear')
                trace = deepcopy(motion.trace)
                reference = list(motion._current_q)
        return backend.published, backend.events, backend.now, trace, reference
    try:
        assert run(None) == run(sink)
        assert sink.health['enqueued'] == 1 and sink.health['dropped_full'] == 2
    finally:
        release.set()
        sink.close(timeout=2.)


def test_disk_and_assessment_are_worker_only_and_output_health(tmp_path, monkeypatch):
    threads = []
    original = LiveLoadObserver._write
    def checking(self, *args, **kwargs):
        threads.append(threading.get_ident())
        return original(self, *args, **kwargs)
    monkeypatch.setattr(LiveLoadObserver, '_write', checking)
    sink = LiveLoadObserver(tmp_path/'live.jsonl', band=ExploratoryBand(10., 20.), max_state_age_s=.1)
    assert sink(record()) and sink(record(2, 1.01))
    health = sink.close(timeout=2.)
    assert health['closed'] and health['written'] == 2 and health['io_errors'] == 0
    assert threads and set(threads) != {threading.get_ident()}
    assert threading.get_ident() not in threads
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert rows[0]['exploratory_band'] == {'onset': 10., 'full': 20.}
    assert rows[-1]['health']['closed']
    samples = [r for r in rows if r['record_type'] == 'publication']
    assert samples[1]['command']['q'][17] == 1.01
    assert samples[1]['assessment']['17']['proposed_reference'] == 1.


def test_worker_faults_are_explicit_and_never_overwrite(tmp_path):
    path = tmp_path/'exists.jsonl'
    path.write_text('research data')
    sink = LiveLoadObserver(path)
    sink.close(timeout=2.)
    assert path.read_text() == 'research data'
    assert sink.health['io_errors'] == 1 and not sink.health['closed']
    sink = LiveLoadObserver(tmp_path/'bad.jsonl', band=ExploratoryBand(10., 20.), max_state_age_s=.1)
    bad = record()
    bad['raw_state']['joint_states'] = [None]
    assert sink(bad)
    sink.close(timeout=2.)
    assert sink.health['assessment_errors'] == 1 and sink.health['written'] == 1


def test_environment_default_off_and_bad_configuration_do_not_change_motion(tmp_path, monkeypatch):
    class Motion:
        _load_observer = None
        load_observation_errors = 0
        def set_load_observer(self, observer): self._load_observer = observer
    motion = Motion()
    for name in ('LOG', 'ONSET_NM', 'FULL_NM', 'MAX_AGE_S'):
        monkeypatch.delenv('IGRIS_TOW_LOAD_' + name, raising=False)
    with observe_from_environment(motion) as sink:
        assert sink is None and motion._load_observer is None
    monkeypatch.setenv('IGRIS_TOW_LOAD_LOG', str(tmp_path/'env.jsonl'))
    monkeypatch.setenv('IGRIS_TOW_LOAD_ONSET_NM', '10')
    with observe_from_environment(motion) as sink:
        assert sink is None and motion._load_observer is None
    assert 'requires' in motion.load_observation_setup_error
    monkeypatch.delenv('IGRIS_TOW_LOAD_ONSET_NM')
    with pytest.raises(RuntimeError, match='original motion fault'):
        with observe_from_environment(motion) as sink:
            assert motion._load_observer is sink
            raise RuntimeError('original motion fault')
    assert motion._load_observer is None and motion._load_observation_context is None
    sink.close(timeout=2.)
    assert not sink.health['io_errors']


@pytest.mark.parametrize('fault', [RuntimeError, KeyboardInterrupt, SystemExit, GeneratorExit])
def test_environment_teardown_isolates_only_ordinary_exceptions(monkeypatch, fault):
    import igris_object_qp.tow_load_live as live
    interrupt = fault('teardown fault')
    class Sink:
        health = {'core_observer_errors': 0}
        def __init__(self, *args, **kwargs):pass
        def close(self, **kwargs):raise interrupt
    class Motion:
        _load_observer = None
        load_observation_errors = 0
        def set_load_observer(self, observer):self._load_observer=observer
    monkeypatch.setattr(live, 'LiveLoadObserver', Sink)
    monkeypatch.setenv('IGRIS_TOW_LOAD_LOG', '/unused-test-path')
    for name in ('ONSET_NM', 'FULL_NM', 'MAX_AGE_S'):
        monkeypatch.delenv('IGRIS_TOW_LOAD_' + name, raising=False)
    motion=Motion()
    if fault is RuntimeError:
        with observe_from_environment(motion) as sink:pass
        assert sink.health['core_observer_errors']==1
    else:
        with pytest.raises(fault) as raised:
            with observe_from_environment(motion) as sink:pass
        assert raised.value is interrupt and sink.health['core_observer_errors']==0
    assert motion._load_observer is None
