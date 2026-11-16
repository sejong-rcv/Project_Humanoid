import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('capture_grasp_pose',
    Path(__file__).parents[1] / 'scripts/capture_grasp_pose.py')
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def test_right_c_debounce_release_and_reconnect():
    gate = capture.RightC()
    assert not gate.update(True, 0)
    assert not gate.update(True, 100_000_000)
    assert not gate.update(False, 200_000_000)
    assert not gate.update(False, 300_000_000)
    assert not gate.update(True, 310_000_000)
    assert gate.update(True, 360_000_000)
    assert not gate.update(True, 400_000_000)
    assert not gate.update(True, 900_000_000)


def state(age=.01):
    return dict(ages_s={'lowstate': age}, **{key: [0.] * 31 for key in
        ('joint_q', 'joint_dq', 'joint_tau_est', 'motor_q', 'motor_tau_est')})


def save(directory, sample):
    return capture.save_capture(directory, sample, trigger_ns=123,
        max_age_s=.25, namespace='igris_c_IG17', joint_names=list(map(str, range(31))))


def test_snapshot_saved_without_overwriting(tmp_path):
    path = save(tmp_path, state())
    second = save(tmp_path, state())
    assert path != second
    data = json.loads(path.read_text())
    assert data['source'] == 'igris_c_IG17/rt/lowstate'
    assert len(data['sample']['joint_tau_est']) == 31
    assert data['qp_settings_modified'] is False


@pytest.mark.parametrize('sample', [None, state(.5), state(-.1),
    dict(state(), joint_q=[float('nan')] * 31), dict(state(), motor_q=[])])
def test_invalid_snapshot_not_saved(tmp_path, sample):
    with pytest.raises(ValueError):
        save(tmp_path, sample)
    assert not list(tmp_path.iterdir())
