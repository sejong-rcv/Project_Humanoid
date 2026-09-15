"""Run with the cuRobo venv: python -m pytest igris/real_client/test_client.py."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from action_chunk import require_state, execution_trajectory
from probe import summarize
from igris_ik.realtime.robot_io import RobotState
from igris_ik.robot.action_chunk import JointActionChunk
from igris_ik.robot.trajectory_executor import TrajectoryExecutor


def test_chunk_sampling_state_identity_and_terminal_hold():
    state = RobotState(seq=1, t_wall=10., t_robot=None, ns='igris_c_IG17',
                       q=np.zeros(31), dq=np.zeros(31), tau=np.zeros(31),
                       mode='ROBOT_STATE_WALK_LOW')
    require_state(state, 'igris_c_IG17', now=10.1)
    for bad in (None, replace(state, ns='igris_c_001'), replace(state, t_wall=9.),
                replace(state, t_wall=11.), replace(state, mode='ROBOT_STATE_LOW')):
        with pytest.raises(ValueError):
            require_state(bad, 'igris_c_IG17', now=10.1)
    q = np.zeros((3, 31)); v = q.copy(); a = np.zeros((2, 31))
    a[:, 15] = [1., -1.]
    q[:, 15] = [0., .00125, .005]; v[:, 15] = [0., .05, 0.]
    chunk = JointActionChunk(.05, q, v, a, {})
    trajectory = execution_trajectory(chunk)
    np.testing.assert_allclose(trajectory.full_q, chunk.sample(np.arange(6)*.02)[0])
    v[-1, 15] = .3
    with pytest.raises(ValueError, match='terminal'):
        execution_trajectory(JointActionChunk(.05, q, v, a, {}))
    tick = [0.]
    executor = TrajectoryExecutor(clock=lambda: tick[0], wait=lambda dt: tick.__setitem__(0, tick[0]+dt))
    submitted = []
    executor.run(trajectory, lambda q, i: (submitted.append(i) or True))
    assert executor.status().completed and submitted == list(range(6))
    assert summarize([0., .01, .02])['hz'] == 100.


def test_real_waist_gains_match_vendor_real_profile():
    import yaml
    from igris_ik.realtime.robot_control import ArmController, ControlConfig, VENDOR_REAL_WAIST_GAINS
    source = Path(__file__).parents[1] / 'configs/controller/params.yaml'
    # Locate the vendor arrays without assuming the node namespace of this YAML.
    def locate(value):
        if isinstance(value, dict):
            if 'kp_real' in value:
                return value
            for child in value.values():
                found = locate(child)
                if found is not None:
                    return found
    gains = locate(yaml.safe_load(source.read_text()))
    assert VENDOR_REAL_WAIST_GAINS == tuple(zip(gains['kp_real'][:3], gains['kd_real'][:3]))
    cfg = ControlConfig(command_waist=True, hold_untracked=False, waist_gains=VENDOR_REAL_WAIST_GAINS)
    state = RobotState(1, 10., None, 'test', np.zeros(31), np.zeros(31), np.zeros(31))
    controller = ArmController(cfg, np.full(31, -3.), np.full(31, 3.))
    controller.arm(state)
    command = controller.tick(10., state)
    np.testing.assert_array_equal(command.kp[:3], [50.] * 3)
    np.testing.assert_array_equal(command.kd[:3], [2.] * 3)
    assert not command.kp[3:15].any()


def test_pose_chunk_cli_through_fake_robot(tmp_path):
    import socket
    import subprocess
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for real cuRobo planning')
    from igris_ik import IKConfig
    from igris_ik.realtime.torso_arms import TorsoArmIK
    from igris_ik.realtime.robot_io import FakeRobot
    ik = TorsoArmIK(IKConfig(waist_mode='fixed', recovery_after_frames=0))
    q0 = ik.default_configuration().q_sdk.copy()
    q0[:3] = 0.
    q0[15:29] = [-.65,.48,-.10,-1.84,.49,.11,.40,-.65,-.48,.09,-1.85,-.48,-.11,.41]
    rows = np.tile(q0, (20, 1))
    amount = np.minimum(np.arange(1, 21)/12., 1.)
    rows[:, [15, 22]] -= .002*(.5-.5*np.cos(np.pi*amount))[:, None]
    poses = [ik.forward(q) for q in rows]
    chunk = tmp_path / 'input.npz'
    np.savez(chunk, left=[np.r_[p.left.position, p.left.wxyz] for p in poses],
             right=[np.r_[p.right.position, p.right.wxyz] for p in poses],
             waist_yaw=rows[:, 0], dt_s=.05, frame='torso')
    endpoints = []
    for _ in range(2):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            endpoints.append(f'tcp://127.0.0.1:{sock.getsockname()[1]}')
    robot = FakeRobot(state_bind=endpoints[0], cmd_bind=endpoints[1], q0=q0,
                      mode='ROBOT_STATE_WALK_LOW', tau_s=.01)
    robot.start()
    try:
        command = [sys.executable, str(Path(__file__).with_name('action_chunk.py')), str(chunk),
                   '--namespace', 'fake', '--state', endpoints[0], '--cmd', endpoints[1]]
        dry = subprocess.run(command+['--output', str(tmp_path/'dry')], capture_output=True, text=True, timeout=60)
        assert dry.returncode == 0, dry.stdout+dry.stderr
        assert robot._q_cmd is None, 'planning must not publish commands'
        live = subprocess.run(command+['--execute', '--output', str(tmp_path/'execute')],
                              capture_output=True, text=True, timeout=60)
        assert live.returncode == 0, live.stdout+live.stderr
        assert robot._q_cmd is not None
        assert abs(robot._q_cmd[15]-q0[15]) > .0001
        assert not robot._kp[3:15].any() and not robot._kp[29:].any()
    finally:
        robot.stop()
