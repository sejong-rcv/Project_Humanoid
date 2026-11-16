from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest
from igris_core import URDF_JOINT_NAMES
from igris_pyroki.constants import SDK_JOINT_NAMES

from igris_object_qp.core_limits import CoreArmLimits
from igris_object_qp.ready_conversion import convert_file, convert_recording, main
from igris_object_qp.ready_trial import plan_operator_ready, execute_ready
from igris_object_qp.skill_recording import load_recording


def merged():
    reference = np.arange(31, dtype=float) * .01
    reference[15:29] = 0
    reference[25] = -1.98
    rows = []
    for i, t in enumerate([0., .51, 1.003]):
        q = reference[15:29].copy()
        q[0] = .1 * t
        q[10] = -1.98 - .05 * t  # Small right elbow lower-bound overshoot.
        rows.append(dict(t_s=t, q=q.tolist(), interpolate_to_next=[i < 2, i < 2]))
    return dict(schema='igris-ready-bimanual-sequence-v1',
        joint_indices=list(range(15, 29)), joint_names=list(URDF_JOINT_NAMES[15:29]),
        coordinate_space='joint', position_unit='rad', reference_q31=reference.tolist(),
        samples=rows, sources={'left': {'path': 'left.json'}, 'right': {'path': 'right.json'}},
        start_times_s={'left': .4, 'right': .7})


def test_conversion_preserves_sources_times_context_and_reports_changes():
    raw = merged()
    before = deepcopy(raw)
    ready, report = convert_recording(raw)
    assert raw == before
    assert ready['schema'] == 'igris-ready-workflow-v1'
    assert ready['joint_names'] == list(SDK_JOINT_NAMES)
    assert ready['controlled_joint_indices'] == list(range(15, 29))
    assert ready['sources'] == raw['sources']
    assert ready['start_times_s'] == raw['start_times_s']
    assert [r['t_s'] for r in ready['samples']] == [r['t_s'] for r in raw['samples']]
    assert ready['duration_s'] == report['output_duration_s'] == 1.003
    assert not ready['trajectory_validated'] and not ready['collision_validated']
    assert not report['robot_commands_sent']
    assert report['scalar_corrected_samples'] == 2
    for original, row in zip(raw['samples'], ready['samples']):
        expected = np.array(raw['reference_q31'])
        expected[15:29] = original['q']
        expected[25] = max(expected[25], -2.)
        np.testing.assert_array_equal(row['q31'], expected)
    changed = [j for j in report['joints'] if j['changed_samples']]
    assert [j['joint_name'] for j in changed] == ['r_elbow_pitch']
    assert report['changes'][0]['joint_indices'] == [25]
    assert report['changes'][-1]['after_rad'] == [-2.]


def test_wrist_projection_and_full_grid_pass_same_core_constraints():
    raw = merged()
    # Perturb a wrist region vertex outside its slanted PJS boundary.
    limits = CoreArmLimits()
    axes, A, b, vertices = limits._wrist_regions[1]
    point = vertices[0]
    edge = int(np.argmin(np.abs(A @ point-b)))
    point = point + .01 * A[edge]
    for row in raw['samples']:
        q = np.asarray(row['q'])
        q[axes-15] = point
        row['q'] = q.tolist()
    ready, report = convert_recording(raw)
    assert report['wrist_corrected_samples'] == 3
    assert ready['conversion']['max_correction_deg'] < 5
    for row in ready['samples']:
        limits.validate(row['q31'])
    again, report2 = convert_recording(ready)
    assert report2['corrected_samples'] == 0
    assert again['samples'] == ready['samples']


@pytest.mark.parametrize('reverse', [False, True])
def test_converted_file_runs_mock_operator_in_both_directions(tmp_path, reverse):
    source = tmp_path/'merged.json'
    source.write_text(json.dumps(merged()))
    original = source.read_bytes()
    output, sidecar = convert_file(source)
    ready = load_recording(output)
    report = json.loads(sidecar.read_text())
    assert source.read_bytes() == original
    assert report['input_file']['sha256'] == hashlib.sha256(original).hexdigest()
    assert report['output_file']['sha256'] == hashlib.sha256(output.read_bytes()).hexdigest()
    measured = np.array(ready['samples'][-1 if reverse else 0]['q31'])
    plan = plan_operator_ready(ready, measured, reverse=reverse)
    clock = [0.]
    calls = []

    class FakeMotion:
        def gains_snapshot(self, joints):
            return dict.fromkeys(joints, dict(kp=200., kd=5.))

        def transition_gains(self, *args, **kwargs):
            return True

        def servo(self, targets, **kwargs):
            assert set(targets) == set(URDF_JOINT_NAMES[15:29])
            clock[0] += kwargs['duration']
            calls.append([targets[j] for j in URDF_JOINT_NAMES[15:29]])

    assert execute_ready(FakeMotion(), plan, lambda: False, lambda _: None,
                         clock=lambda: clock[0]) == 'ENDED'
    np.testing.assert_allclose(calls[-1], ready['samples'][0 if reverse else -1]['q31'][15:29])
    assert report['preflight']['goto_home' if reverse else 'ready']['peak_velocity_rad_s'] == plan.peak


def test_large_correction_gap_and_invalid_inputs_rejected():
    raw = merged()
    raw['samples'][1]['q'][10] = -2.5
    with pytest.raises(ValueError, match='correction budget|conversion budget'):
        convert_recording(raw)
    raw = merged()
    raw['samples'][0]['interpolate_to_next'][1] = False
    with pytest.raises(ValueError, match='receive gap'):
        convert_recording(raw)
    raw = merged()
    raw['samples'][1]['q'][0] = float('nan')
    with pytest.raises(ValueError):
        convert_recording(raw)
    raw = merged()
    raw['joint_names'].reverse()
    with pytest.raises(ValueError, match='joint order'):
        convert_recording(raw)
    for scale in [.9, float('nan'), float('inf')]:
        with pytest.raises(ValueError, match='time_scale'):
            convert_recording(merged(), time_scale=scale)
    for budget in [-1., float('nan')]:
        with pytest.raises(ValueError, match='max_correction_deg'):
            convert_recording(merged(), max_correction_deg=budget)


def test_local_retiming_preserves_path_and_limits_speed():
    raw = merged()
    for row in raw['samples']:
        row['t_s'] *= .02
    ready, report = convert_recording(raw)
    assert ready['duration_s'] > raw['samples'][-1]['t_s']
    assert report['timing']['stretched_intervals'] > 0
    assert report['timing']['peak_output_segment_rad_s'] <= .95+1e-10
    assert ready['replay_velocity_limit_rad_s'] == 1.
    # Only the time parameter changes relative to ordinary position conditioning.
    normal, _ = convert_recording(merged())
    assert [r['q31'] for r in normal['samples']] == [r['q31'] for r in ready['samples']]
    for direction in ('ready', 'goto_home'):
        assert report['preflight'][direction]['peak_velocity_rad_s'] <= .95+1e-10
    for velocity in (0., 1.1, float('nan')):
        with pytest.raises(ValueError, match='velocity_rad_s'):
            convert_recording(raw, velocity_rad_s=velocity)
    ready, report = convert_recording(raw, time_scale=50.)
    assert ready['duration_s'] == pytest.approx(1.003)
    assert report['time_scale'] == 50.
    assert report['timing']['stretched_intervals'] == 0


def test_failed_preflight_writes_nothing_and_never_overwrites(tmp_path):
    source = tmp_path/'input.json'
    source.write_text(json.dumps(merged()))
    with pytest.raises(ValueError, match='different files'):
        convert_file(source, source)
    with pytest.raises(ValueError, match='budget'):
        convert_file(source, max_correction_deg=0.)
    assert list(tmp_path.iterdir()) == [source]
    output, report = convert_file(source)
    before = {p: p.read_bytes() for p in (source, output, report)}
    with pytest.raises(FileExistsError):
        convert_file(source)
    assert all(p.read_bytes() == raw for p, raw in before.items())


def test_cli(tmp_path, capsys):
    source = tmp_path/'input with spaces.json'
    source.write_text(json.dumps(merged()))
    main([str(source)])
    text = capsys.readouterr().out
    assert 'OFFLINE ONLY' in text and 'REPORT ' in text and '(PASS)' in text
    with pytest.raises(SystemExit) as exc:
        main([str(source)])
    assert exc.value.code == 2
