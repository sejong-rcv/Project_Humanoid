import hashlib
import json
import shutil

import numpy as np
import pytest

from igris_object_qp.skill_library import DEFAULT_LIBRARY, list_skills, load_skill, main
from igris_object_qp.ready_pitch import pitch_trajectory


def test_ready_preserves_complete_reference_motion():
    skill = load_skill('ready')
    assert skill.duration_s == 10.0
    assert len(skill.recording['samples']) == 1001
    np.testing.assert_array_equal(skill.start_q31, np.zeros(31))
    assert list(dict.fromkeys(s['segment'] for s in skill.recording['samples'])) == [
        'roll_5', 'pitch_back_59_elbow_40', 'hold_pitch_fold_elbow_114',
        'elbow_held_pitch_returns_0', 'ready']
    np.testing.assert_array_equal(
        np.asarray([row['q31'] for row in skill.recording['samples']]),
        np.asarray([row['q31'] for row in pitch_trajectory()]),
    )
    expected = np.zeros(31)
    expected[[16, 18, 23, 25]] = np.deg2rad([5, -114, -5, -114])
    np.testing.assert_allclose(skill.end_q31, expected)


def test_registered_ready_asset_respects_core_arm_limits():
    from igris_object_qp.core_limits import CoreArmLimits

    skill = load_skill('ready')
    limits = CoreArmLimits()
    for row in skill.recording['samples']:
        limits.validate(row['q31'])
    assert not skill.recording['collision_validated']
    assert not skill.recording['home_verified']  # Preserve original evidence.
    assert skill.recording['validation']['sampled_table_check_passed'] is False
    assert skill.recording['validation']['table_approximation_min_clearance_m'] < 0
    assert 'table_front_x_m' in skill.recording['environment']
    assert skill.recording['validation']['diagnostic_only']
    assert not skill.recording['validation']['table_geometry_complete']
    assert not skill.recording['validation']['self_collision_checked']


def test_start_check_rejects_replaying_from_ready():
    skill = load_skill('ready')
    skill.check_start(np.zeros(31), tolerance_rad=0.01)
    with pytest.raises(ValueError, match='start configuration mismatch'):
        skill.check_start(skill.end_q31, tolerance_rad=0.01)
    with pytest.raises(ValueError, match='finite'):
        skill.check_start(np.full(31, np.nan), tolerance_rad=0.01)


def test_unknown_and_return_skill_are_not_ready_aliases():
    assert 'ready' in list_skills()
    for name in ('return_to_ready', 'box_approach', '../ready'):
        with pytest.raises(ValueError, match='Unknown skill'):
            load_skill(name)


def test_changed_asset_is_detected(tmp_path):
    shutil.copytree(DEFAULT_LIBRARY / 'ready', tmp_path / 'ready')
    path = tmp_path / 'ready' / 'trajectory.json'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_skill('ready', library=tmp_path)


def test_nonhome_asset_cannot_claim_home_start(tmp_path):
    shutil.copytree(DEFAULT_LIBRARY / 'ready', tmp_path / 'ready')
    path = tmp_path / 'ready' / 'trajectory.json'
    data = json.loads(path.read_text())
    data['samples'][0]['q31'][0] = 0.2
    path.write_text(json.dumps(data))
    spec_path = tmp_path / 'ready' / 'skill.json'
    spec = json.loads(spec_path.read_text())
    spec['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='must start'):
        load_skill('ready', library=tmp_path)


def test_named_cli_lookup(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['skill_library', 'show', 'ready'])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result['name'] == 'ready'
    assert result['samples'] == 1001
    assert result['start_condition'] == 'home_zero'
