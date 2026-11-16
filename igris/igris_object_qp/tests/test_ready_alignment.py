import json
import os
import socket
import threading

import numpy as np
import pytest

from igris_object_qp.ready_sequence import Recorder, SequenceReader
from igris_object_qp.ready_alignment import Alignment, AlignedPlayback


def recording(side, times, slope=1., max_gap=.5):
    def state(t):
        return dict(ages_s={'lowstate': 0.}, received_monotonic_s=t,
                    joint_q=[slope*t+i*.001 for i in range(31)], joint_dq=[slope]*31)
    recorder = Recorder(side, max_gap_s=max_gap)
    recorder.start(state(times[0]), namespace='synthetic', domain=0)
    for t in times[1:]:
        recorder.feed(state(t))
    return recorder.data


def alignment():
    return Alignment(recording('left', np.arange(0, 2.01, .1)),
                     recording('right', np.arange(0, 3.01, .1), slope=2.))


def test_independent_origins_same_common_clock():
    a = alignment()
    a.set_starts(.35, 1.2)
    assert a.duration == pytest.approx(1.8)
    q, info = a.sample(.5)
    np.testing.assert_allclose(q[15:22], .85+np.arange(15, 22)*.001)
    np.testing.assert_allclose(q[22:29], 3.4+np.arange(22, 29)*.001)
    assert [e['source_time_s'] for e in info] == pytest.approx([.85, 1.7])
    np.testing.assert_allclose(q[:15], a.reference[:15])
    np.testing.assert_allclose(q[29:], a.reference[29:])


def test_shorter_arm_holds_final_and_no_time_scaling():
    a = alignment()
    a.set_starts(1., 0.)
    q, info = a.sample(2.)
    assert info[0]['end_hold'] and not info[1]['end_hold']
    np.testing.assert_allclose(q[15:22], 2.+np.arange(15, 22)*.001)
    np.testing.assert_allclose(q[22:29], 4.+np.arange(22, 29)*.001)


def test_save_and_replay_exact_alignment_preserving_files(tmp_path):
    a = alignment()
    a.set_starts(.35, 1.2)
    sources = {'left': tmp_path/'left.json', 'right': tmp_path/'right.json'}
    for path, player in zip(sources.values(), a.players):
        path.write_text(json.dumps(player.data))
    originals = [p.read_bytes() for p in sources.values()]
    path = a.save(tmp_path/'merged', sources)
    data = json.loads(path.read_text())
    player = AlignedPlayback(data)
    for t in np.linspace(0, a.duration, 200):
        np.testing.assert_allclose(player.sample(t)[0], a.sample(t)[0], atol=1e-10)
    assert data['start_times_s'] == {'left': .35, 'right': 1.2}
    assert data['sources']['left']['canonical_json_sha256']
    assert len(data['samples'][0]['q']) == 14
    assert 'dq' not in data['samples'][0]
    assert not data['trajectory_validated']
    assert [p.read_bytes() for p in sources.values()] == originals
    assert a.save(tmp_path/'merged', sources) != path


def test_gap_only_holds_affected_arm_even_after_export():
    a = Alignment(recording('left', [0., .1, 1.], max_gap=.25),
                  recording('right', np.arange(0, 1.01, .1), max_gap=.25))
    a.set_starts(.2, .1)  # Start inside left's reception gap.
    data = a.export({'left': 'left', 'right': 'right'})
    player = AlignedPlayback(data)
    for t in [0., .05, .2, .65, .799, .8, .85, .9]:
        np.testing.assert_allclose(player.sample(t)[0], a.sample(t)[0], atol=1e-10)
    q, _, gap = player.sample(.25)
    assert gap
    np.testing.assert_allclose(q[15:22], .1+np.arange(15, 22)*.001)
    np.testing.assert_allclose(q[22:29], .35+np.arange(22, 29)*.001)


def test_side_validation_and_empty_remaining():
    a = alignment()
    with pytest.raises(ValueError): Alignment(a.players[1].data, a.players[0].data)
    for start in [-1., float('nan'), 10.]:
        with pytest.raises(ValueError): a.set_starts(start, 0.)
    a.set_starts(*(p.duration for p in a.players))
    assert a.duration == 0.
    with pytest.raises(ValueError): a.export({'left': 'left', 'right': 'right'})


def test_operator_loader_preserves_times_arms_and_provenance(tmp_path):
    from igris_object_qp.skill_recording import load_recording
    a = alignment()
    a.set_starts(.35, 1.2)
    path = a.save(tmp_path, {'left': 'left', 'right': 'right'})
    ready = load_recording(path)
    assert ready['schema'] == 'igris-ready-workflow-v1'
    assert ready['source_schema'] == 'igris-ready-bimanual-sequence-v1'
    assert ready['start_times_s'] == {'left': .35, 'right': 1.2}
    assert ready['controlled_joint_indices'] == list(range(15, 29))
    assert 'ready_execution_error' not in ready
    for row in ready['samples']:
        np.testing.assert_allclose(row['q31'], a.sample(row['t_s'])[0])


def test_missing_interval_not_silently_bridged_for_robot(tmp_path):
    from igris_object_qp.skill_recording import load_recording
    from igris_object_qp.ready_trial import plan_ready
    a = Alignment(recording('left', [0., .1, 1.], max_gap=.25),
                  recording('right', np.arange(0, 1.01, .1)))
    ready = load_recording(a.save(tmp_path, {'left': 'left', 'right': 'right'}))
    assert 'receive gap' in ready['ready_execution_error']
    with pytest.raises(ValueError, match='receive gap'):
        plan_ready(ready, np.zeros(31))


@pytest.mark.skipif(os.environ.get('IGRIS_VISER_SMOKE') != '1', reason='Opt-in localhost Viser smoke')
def test_alignment_and_merged_viewer_start_without_dds(tmp_path, monkeypatch, capsys):
    from igris_object_qp import ready_alignment_preview as editor
    from igris_object_qp import ready_sequence_preview as viewer
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
    monkeypatch.setenv('JAX_PLATFORMS', 'cpu')
    a = alignment()
    sources = {side: tmp_path/f'{side}.json' for side in ('left', 'right')}
    for path, player in zip(sources.values(), a.players):
        path.write_text(json.dumps(player.data))
    merged = a.save(tmp_path/'merged', sources)

    def no_dds(*args, **kwargs):
        pytest.fail('Offline alignment must not connect to DDS')

    original_sleep = editor.time.sleep

    def stop_main_loop(seconds):
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt
        original_sleep(seconds)

    monkeypatch.setattr(SequenceReader, 'start', no_dds)
    monkeypatch.setattr(editor.time, 'sleep', stop_main_loop)
    editor.main(['--left', str(sources['left']), '--right', str(sources['right']), '--port', '0'])
    viewer.main([str(merged), '--port', '0'])
    assert capsys.readouterr().out.count('OFFLINE ONLY') == 2
