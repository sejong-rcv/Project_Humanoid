import json
import os
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from igris_object_qp.ready_sequence import Recorder, SequenceReader, validate
from igris_object_qp.ready_sequence_preview import Playback


def state(t=100., offset=0.):
    return dict(joint_q=[i*.01+offset for i in range(31)], joint_dq=[.1]*31,
                ages_s={'lowstate': .001}, source_header={'sequence': int(t*1000)},
                received_monotonic_s=t)


def start(side='left', **kwargs):
    recorder = Recorder(side, **kwargs)
    recorder.start(state(), namespace='igris_c_IG17', domain=0)
    return recorder


@pytest.mark.parametrize('side,indices', [('left', list(range(15, 22))), ('right', list(range(22, 29)))])
def test_sequence_time_joint_order_and_preservation(tmp_path, side, indices):
    recorder = start(side)
    for i in range(1, 101):
        recorder.feed(state(100+i*.01, i*.001))
    path = recorder.save(tmp_path, now=101.)
    data = validate(json.loads(path.read_text()))
    assert path.parent.name == side
    assert data['joint_indices'] == indices
    assert data['sample_count'] == 101
    assert data['duration_s'] == 1.
    assert data['quality'] == 'recorded'
    assert data['samples'][0]['t_s'] == 0.
    assert data['samples'][-1]['q'] == [state(101., .1)['joint_q'][i] for i in indices]
    assert data['samples'][-1]['dq'] == [.1]*7
    assert not data['trajectory_validated']
    recorder.start(state(), namespace='igris_c_IG17', domain=0)
    recorder.feed(state(100.02))
    path2 = recorder.save(tmp_path, now=100.02)
    assert path != path2 and path.exists()


def test_downsample_no_duplicates_and_no_stale_padding(tmp_path):
    recorder = start()
    for t in [100., 99., 100.001, 100.005, 100.01, 100.02]:
        recorder.feed(state(t))
    data = json.loads(recorder.save(tmp_path, now=102.).read_text())
    assert len(data['samples']) == 3
    assert data['duration_s'] == pytest.approx(.02)
    assert data['last_receive_age_at_stop_s'] == pytest.approx(1.98)
    assert data['quality'] == 'gaps_or_invalid_samples'


def test_gaps_and_invalid_samples_not_interpolated(tmp_path):
    recorder = start()
    broken = state(100.01)
    broken['joint_q'][19] = float('nan')
    recorder.feed(broken)
    recorder.feed(state(100.5, .5))
    data = json.loads(recorder.save(tmp_path, now=100.5).read_text())
    assert data['invalid_samples'] == 1
    assert data['gaps'] == [{'start_s': 0., 'end_s': .5}]
    player = Playback(data)
    q, index, gap = player.sample(.25)
    assert gap and index == 0
    np.testing.assert_allclose(q, state()['joint_q'])
    q, index, gap = player.sample(.5)
    assert not gap and index == 1
    np.testing.assert_allclose(q[15:22], np.asarray(state()['joint_q'][15:22])+.5)


def test_playback_interpolates_selected_arm_only():
    recorder = start('right')
    recorder.feed(state(100.1, .2))
    player = Playback(recorder.data)
    q, index, gap = player.sample(.05)
    expected = np.asarray(state()['joint_q'])
    expected[22:29] += .1
    np.testing.assert_allclose(q, expected)
    assert not gap and index == 0
    assert player.sample(-1)[1] == 0
    assert player.sample(100)[1] == 1


def test_max_duration_and_stop_do_not_append(tmp_path):
    recorder = start(max_duration_s=.1)
    recorder.feed(state(100.02))
    recorder.feed(state(100.2))
    assert not recorder.active
    recorder.feed(state(100.3))
    data = json.loads(recorder.save(tmp_path, now=100.3).read_text())
    assert len(data['samples']) == 2
    assert data['stop_reason'] == 'maximum duration reached'
    recorder.feed(state(100.4))
    assert recorder.data is None


def test_reader_records_each_callback_without_polling(monkeypatch):
    recorder = Recorder('left')
    reader = SequenceReader(recorder)
    clock = [100.]
    monkeypatch.setattr('time.monotonic', lambda: clock[0])
    message = SimpleNamespace(header=SimpleNamespace(seq=1, sec=100, nanosec=0),
        joint_state=[SimpleNamespace(q=i*.01, dq=0.) for i in range(31)])
    reader.put(message)
    assert reader.snapshot()['receive_stats']['received_count'] == 1
    recorder.start(reader.snapshot(), namespace='robot', domain=0)
    clock[0] += .02
    message.joint_state[15].q = .4
    reader.put(message)
    assert len(recorder.data['samples']) == 2
    assert recorder.data['samples'][-1]['q'][0] == .4


@pytest.mark.parametrize('problem', ['snapshot', 'one_sample', 'bad_time', 'bad_order', 'bad_q'])
def test_invalid_sequences_rejected(problem):
    recorder = start()
    recorder.feed(state(100.1))
    data = recorder.data
    if problem == 'snapshot': data['schema'] = 'igris-ready-arm-pose-v1'
    if problem == 'one_sample': data['samples'].pop()
    if problem == 'bad_time': data['samples'][1]['t_s'] = 0.
    if problem == 'bad_order': data['joint_indices'].reverse()
    if problem == 'bad_q': data['samples'][0]['q'][0] = float('nan')
    with pytest.raises(ValueError): Playback(data)


def test_stale_start_and_unsaved_overwrite_rejected(tmp_path):
    recorder = Recorder('left')
    stale = state()
    stale['ages_s']['lowstate'] = 1.
    with pytest.raises(ValueError): recorder.start(stale, namespace='robot', domain=0)
    recorder = start()
    with pytest.raises(ValueError): recorder.start(state(), namespace='robot', domain=0)
    with pytest.raises(ValueError): recorder.save(tmp_path, now=100.)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.environ.get('IGRIS_VISER_SMOKE') != '1', reason='Opt-in localhost Viser smoke')
def test_offline_viewer_model_start_and_stop(tmp_path, monkeypatch, capsys):
    # Real Viser/model smoke, with a synthetic file and no subscriber startup.
    from igris_object_qp import ready_sequence_preview as preview
    # Fail before Viser's background thread if the environment denies bind().
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
    monkeypatch.setenv('JAX_PLATFORMS', 'cpu')
    recorder = start()
    recorder.feed(state(100.1, .01))
    path = recorder.save(tmp_path, now=100.1)

    def no_dds(*args, **kwargs):
        pytest.fail('Offline playback must never start DDS')

    original_sleep = preview.time.sleep

    def stop_main_loop(seconds):
        import threading
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt
        original_sleep(seconds)

    monkeypatch.setattr(SequenceReader, 'start', no_dds)
    monkeypatch.setattr(preview.time, 'sleep', stop_main_loop)
    preview.main([str(path), '--port', '0'])
    assert 'OFFLINE ONLY' in capsys.readouterr().out
