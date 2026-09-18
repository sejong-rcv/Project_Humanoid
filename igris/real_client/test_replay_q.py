import json
import copy
from dataclasses import replace
from pathlib import Path
import socket
import sys
import time
import tomllib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from replay_q import DEFAULT_GAINS_CONFIG, _start_tolerance, approach_frames, execute, gains, load_replay
from igris_ik.assets import load_default_pose
from igris_ik.constants import UPPER_BODY_SDK_INDICES as OWNED
from igris_ik.realtime.robot_io import FakeRobot
from igris_ik.robot_geometry import RobotGeometry


def recording(path):
    q = load_default_pose().q_sdk.copy()
    q[:3] = 0.
    q[15:29] = [-.65,.48,-.10,-1.84,.49,.11,.40,-.65,-.48,.09,-1.85,-.48,-.11,.41]
    values = np.tile(q[OWNED], (32, 1))
    values[0] = 0.  # DISARMED sentinel must never become a command
    values[1:, 3] += .002 * np.minimum(np.arange(31)/15., 1.)
    data = dict(q_command_rad=values, command_sdk_indices=OWNED,
                command_t_s=np.arange(32)*.02,
                mode=np.array(['DISARMED']+['FOLLOWING']*31), trip=np.full(32, ''))
    np.savez(path, **data)
    return q, data


def test_core_and_ik_joint_layouts_match():
    from igris_core import UPPER_BODY_INDICES, URDF_JOINT_NAMES
    from igris_ik.constants import URDF_JOINT_NAMES as IK_NAMES
    assert tuple(IK_NAMES) == URDF_JOINT_NAMES
    np.testing.assert_array_equal(OWNED, UPPER_BODY_INDICES)


def test_recorded_command_contract_and_failure_gates(tmp_path):
    path = tmp_path/'q.npz'
    q0, data = recording(path)
    plan = load_replay(path)
    np.testing.assert_allclose(plan.full_q[0, OWNED], q0[OWNED])
    assert plan.rate_hz == 50 and plan.duration_s == .6
    assert not plan.full_q[:, 3:15].any()
    for key, value in (
        ('command_sdk_indices', OWNED[::-1]),
        ('command_t_s', np.zeros(32)),
        ('trip', np.full(32, 'held_pose_invalid')),
        ('mode', np.array(['DISARMED']+['FOLLOWING']*10+['ARMED']+['FOLLOWING']*20)),
        ('q_command_rad', np.full((32, 17), np.nan)),
    ):
        np.savez(path, **{**data, key: value})
        with pytest.raises(ValueError):
            load_replay(path)
    kp, kd = gains()
    assert not kp[3:15].any() and not kp[29:].any()
    # Replay gains, including waist gains, come from the editable TOML below.
    from igris_core import joint_index
    for name, pair in tomllib.loads(DEFAULT_GAINS_CONFIG.read_text())['motion']['gains'].items():
        assert (kp[joint_index(name)], kd[joint_index(name)]) == (pair['kp'], pair['kd'])
    assert _start_tolerance(.06) == .06
    for bad in (0., -.01, .1001, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='start tolerance'):
            _start_tolerance(bad)


def test_gain_config_rejects_typo_missing_unowned_invalid_and_kd_over_limit():
    base = tomllib.loads(DEFAULT_GAINS_CONFIG.read_text())
    cases = []
    bad = copy.deepcopy(base); del bad['motion']['gains']['left_elbow_pitch']; cases.append(bad)
    bad = copy.deepcopy(base); bad['motion']['gains']['neck_yaw'] = {'kp': 200., 'kd': 1.}; cases.append(bad)
    bad = copy.deepcopy(base); bad['motion']['gains']['left_elbow_pitch']['kpp'] = 2.; cases.append(bad)
    for field, value in [('kp', float('nan')), ('kp', -1.), ('kp', True), ('kp', '200'),
                         ('kd', 5.01)]:
        bad = copy.deepcopy(base); bad['motion']['gains']['left_shoulder_pitch'][field] = value; cases.append(bad)
    for bad in cases:
        with pytest.raises(ValueError):
            gains(bad)


def test_cli_uses_selected_gain_config_without_execution(tmp_path):
    import subprocess
    recording(tmp_path/'q.npz')
    config = tmp_path/'gains.toml'
    profile = tomllib.loads(DEFAULT_GAINS_CONFIG.read_text())['motion']['gains']
    config.write_text('\n'.join(f'[motion.gains.{name}]\nkp = 400.0\nkd = 0.8\n'
                                for name in profile))
    output = tmp_path/'should_not_be_created'
    result = subprocess.run([sys.executable, str(Path(__file__).with_name('replay_q.py')),
        str(tmp_path/'q.npz'), '--gains-config', str(config), '--output', str(output)],
        cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout+result.stderr
    metadata, _ = json.JSONDecoder().raw_decode(result.stdout)
    assert metadata['gains_config'] == str(config)
    assert metadata['kp_sdk17'] == [400.]*17
    assert metadata['kd_sdk17'][3:] == [.8]*14
    assert not metadata['hardware_executed'] and not output.exists()


def test_requested_gains_survive_command_and_native_bridge_validation():
    import importlib
    from igris_ik.realtime.robot_io import RobotCommand
    sys.path.insert(0, str(Path(__file__).parents[1] / 'igris_curobo/tools'))
    bridge = importlib.import_module('sdk_zmq_bridge')
    kp, kd = gains()
    cmd = RobotCommand(1, time.time(), np.zeros(31), np.zeros(31), kp, kd, np.ones(5, dtype=int))
    payload = json.loads(cmd.to_json())
    bridge.validate_arm_command(payload, command_waist=True)
    np.testing.assert_array_equal(payload['kp'], kp)
    np.testing.assert_array_equal(payload['kd'], kd)
    requested = {**payload, 'kp': payload['kp'].copy()}
    requested['kp'][15] = 400.
    bridge.validate_arm_command(requested, command_waist=True)
    for index in range(15, 29):
        bad = {**payload, 'kd': payload['kd'].copy()}
        bad['kd'][index] = 5.01
        with pytest.raises(ValueError, match='5.0 limit'):
            bridge.validate_arm_command(bad, command_waist=True)
    for index in (3, 29, 30):
        bad = {**payload, 'kp': payload['kp'].copy()}
        bad['kp'][index] = 1.
        with pytest.raises(ValueError, match='unowned axes'):
            bridge.validate_arm_command(bad, command_waist=True)


@pytest.mark.parametrize('approach', [False, True])
def test_q_replay_through_local_fake_robot(tmp_path, approach):
    q0, _ = recording(tmp_path/'q.npz')
    plan = load_replay(tmp_path/'q.npz')
    if approach:
        q0[15] -= .15  # outside the original 0.05-rad gate
    endpoints = []
    for _ in range(2):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            endpoints.append(f'tcp://127.0.0.1:{sock.getsockname()[1]}')
    robot = FakeRobot(*endpoints, q0=q0, mode='ROBOT_STATE_WALK_LOW')
    config = tomllib.loads(DEFAULT_GAINS_CONFIG.read_text())
    if approach:
        config['motion']['gains']['left_shoulder_pitch'] = {'kp': 180., 'kd': .7}
        config['motion']['gains']['right_wrist_pitch'] = {'kp': 350., 'kd': .8}
    expected_kp, expected_kd = gains(config)
    robot.start()
    try:
        assert execute(plan, 'fake', *endpoints, tmp_path, approach=approach, gain_config=config) == 0
        result = json.loads((tmp_path/'result.json').read_text())
        assert result['executed'] and result['executor']['completed']
        np.testing.assert_array_equal(result['kp_sdk17'], expected_kp[OWNED])
        np.testing.assert_array_equal(result['kd_sdk17'], expected_kd[OWNED])
        np.testing.assert_array_equal(robot._kp, expected_kp)
        timing = result['validation_timing_ms']
        assert timing['samples'] == result['executor']['submitted_samples']
        assert 0 < timing['collision_ms']['mean'] <= timing['validation_ms']['mean']
        assert timing['validation_ms']['max'] <= 20.
        commands = [json.loads(line) for line in (tmp_path/'execution.jsonl').read_text().splitlines()]
        np.testing.assert_allclose(np.array(commands[0]['q'])[OWNED], q0[OWNED])
        np.testing.assert_allclose(np.array(commands[-1]['q'])[OWNED], plan.full_q[-1, OWNED])
        assert not np.array(commands[-1]['q'])[3:15].any()
        assert result['executor']['effective_update_rate_hz'] == pytest.approx(50., abs=1.)
    finally:
        robot.stop()


def test_approach_limits_and_preflight_collision_rejection(tmp_path):
    target, _ = recording(tmp_path/'q.npz')
    start = load_default_pose().q_sdk.copy()
    frames = approach_frames(start, target, RobotGeometry())
    np.testing.assert_allclose(frames[0], start)
    np.testing.assert_allclose(frames[-1, OWNED], target[OWNED])
    velocity = np.diff(frames, axis=0)*50
    assert np.max(np.abs(velocity)) <= .3
    assert np.max(np.abs(np.diff(velocity, axis=0)*50)) <= 1.
    class Blocked:
        def command_guard(self, previous, candidate):
            return 'full_body_collision'
    with pytest.raises(ValueError, match='before publishing'):
        approach_frames(start, target, Blocked())


@pytest.mark.parametrize('failure', ['timeout', 'collision'])
def test_replay_keeps_validation_stops_and_records_rejected_frame(tmp_path, monkeypatch, failure):
    class FailingGeometry(RobotGeometry):
        calls = 0
        def command_guard(self, previous, candidate):
            self.calls += 1
            reason = super().command_guard(previous, candidate)
            if self.calls == 3:  # preflight and first command pass; second command must not publish
                if failure == 'collision':
                    return 'full_body_collision'
                time.sleep(.025)
            return reason
    monkeypatch.setattr('replay_q.RobotGeometry', FailingGeometry)
    q0, _ = recording(tmp_path/'q.npz')
    plan = load_replay(tmp_path/'q.npz')
    endpoints = []
    for _ in range(2):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            endpoints.append(f'tcp://127.0.0.1:{sock.getsockname()[1]}')
    robot = FakeRobot(*endpoints, q0=q0, mode='ROBOT_STATE_WALK_LOW')
    robot.start()
    try:
        assert execute(plan, 'fake', *endpoints, tmp_path) == 2
        result = json.loads((tmp_path/'result.json').read_text())
        assert result['executor']['submitted_samples'] == 1
        assert len((tmp_path/'execution.jsonl').read_text().splitlines()) == 1
        rejected = result['rejected_sample']
        assert rejected['timing']['index'] == 1
        assert len(rejected['measured_q']) == 31
        if failure == 'timeout':
            assert rejected['timing']['validation_ms'] >= 25.
            assert 'command validation exceeded 20 ms:' in result['error']
            assert 'collision' in result['error'] and 'state receive' in result['error']
        else:
            assert 'full_body_collision' in result['error']
    finally:
        robot.stop()


@pytest.mark.parametrize('tolerance,completed', [(.05, False), (.06, True)])
def test_approach_with_persistent_tracking_offset(tmp_path, tolerance, completed):
    class BiasedRobot(FakeRobot):
        def _step(self, sequence, dt, uptime_s):
            state = super()._step(sequence, dt, uptime_s)
            measured = state.q.copy()
            measured[22] += .0536  # measured IG17 right shoulder steady tracking error
            return replace(state, q=measured)
    q0, _ = recording(tmp_path/'q.npz')
    plan = load_replay(tmp_path/'q.npz')
    endpoints = []
    for _ in range(2):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            endpoints.append(f'tcp://127.0.0.1:{sock.getsockname()[1]}')
    robot = BiasedRobot(*endpoints, q0=q0, mode='ROBOT_STATE_WALK_LOW')
    robot.start()
    try:
        code = execute(plan, 'fake', *endpoints, tmp_path, approach=True, start_tolerance_rad=tolerance)
        result = json.loads((tmp_path/'result.json').read_text())
        assert code == (0 if completed else 2)
        assert result['executor']['completed'] == completed
        assert result['approach_requested'] and result['start_tolerance_rad'] == tolerance
        assert result['approach_final_error_joint'] == 'r_shoulder_pitch'
        assert .05 < result['approach_final_error_rad'] < .06
        commands = [json.loads(s) for s in (tmp_path/'execution.jsonl').read_text().splitlines()]
        if completed:
            np.testing.assert_array_equal(commands[-1]['q'], plan.full_q[-1])
        else:
            assert 'r_shoulder_pitch error' in result['error']
            assert commands[-1]['index'] < round(result['approach_duration_s']*50)
    finally:
        robot.stop()
