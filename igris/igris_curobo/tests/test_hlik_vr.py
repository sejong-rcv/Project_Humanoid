"""Real learned HL-IK + existing teleop guards, with CPU/loopback inputs only."""
import json
import sys
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from igris.hl_ik.vr_adapter import HLIKTeleopIK
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime.retarget import DeltaCalibration, hmd_waist_yaw
from tests.test_vr_teleop_sim import _FakeVrStream, _free_port, _hands, _turned


def ready_q(ik):
    q = ik.default_configuration().q_sdk.copy()
    q[:3] = 0.
    q[[15, 22]] = -.5
    q[[16, 23]] = [.4, -.4]
    q[[18, 25]] = -1.7
    return q


def test_cli_selects_hlik_and_passes_checkpoint(monkeypatch):
    from igris_ik.cli import vr_teleop
    calls = []
    monkeypatch.setattr('igris_ik.realtime.vr_teleop.run_vr_teleop', lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(sys, 'argv', ['igris-vr-teleop', '--address', '127.0.0.1',
                                    '--state', 'test', '--cmd', 'test'])
    vr_teleop()
    assert calls[0]['ik_backend'] == 'hlik'
    assert calls[0]['hlik_checkpoint'] is None


def test_controller_to_torso_mapping_and_sdk_yaw_sign():
    ik = HLIKTeleopIK()
    q = ready_q(ik)
    robot = ik.forward(q)
    # Arbitrary initial heading and hand orientations; capture always maps to robot FK.
    op = _turned(robot, 37.)
    mapping = DeltaCalibration(body_relative=True, direct_hmd_yaw=True)
    mapping.calibrate(op, robot)
    turn = _turned(op, 28.)
    goal = mapping.map(turn)
    for name in ('left', 'right'):
        np.testing.assert_allclose(getattr(goal, name).position, getattr(robot, name).position, atol=1e-12)
        assert abs(np.dot(getattr(goal, name).wxyz, getattr(robot, name).wxyz)) == pytest.approx(1.)
    waist = hmd_waist_yaw(turn.head, mapping.head_yaw_rad, 0., [-1.5, 1.5])
    assert waist == pytest.approx(-np.deg2rad(28))
    ik.full_geometry.update(q)
    zero = ik.full_geometry.urdf.get_transform('torso', 'base_link')[:3, :3].copy()
    q[0] = waist
    ik.full_geometry.update(q)
    spun = ik.full_geometry.urdf.get_transform('torso', 'base_link')[:3, :3]
    assert Rotation.from_matrix(spun @ zero.T).as_rotvec()[2] == pytest.approx(np.deg2rad(28), abs=1e-5)
    # Forward motion in the current head-yaw axes is torso +x, including after a turn.
    yaw = mapping.frame_yaw_rad
    moved = UpperBodyTargets(turn.left.translated(Rotation.from_euler('z', yaw).apply([.025, 0, 0])),
                             turn.right, head=turn.head)
    np.testing.assert_allclose(mapping.map(moved).left.position, robot.left.position+[.025, 0, 0], atol=1e-12)
    # Head roll/pitch change alone does not modify the body frame or waist.
    tilted = UpperBodyTargets(turn.left, turn.right,
        head=Pose(turn.head.position, Rotation.from_euler('xyz', [.2, -.3, yaw]).as_quat(scalar_first=True)))
    np.testing.assert_allclose(mapping.map(tilted).left.position, goal.left.position, atol=1e-12)
    assert hmd_waist_yaw(tilted.head, mapping.head_yaw_rad, 0., [-1.5, 1.5]) == pytest.approx(waist)


def test_learned_solver_history_offsets_and_rejected_rollback():
    ik = HLIKTeleopIK()
    q = ready_q(ik)
    offsets = np.zeros(31); offsets[[15, 22]] = [.01, -.01]
    ik.lock_to(q, joint_offsets=offsets)
    origin = ik.forward(q)
    ik.solver.set_q(ik._solver_q(q))
    solver_ee = ik.solver.states()[:, :7].copy(); solver_ee[:, :3] += ik.solver.shoulder
    for p, expected in zip((origin.left, origin.right), solver_ee):
        np.testing.assert_allclose(p.position, expected[:3], atol=1e-7)
        assert abs(np.dot(p.wxyz, expected[3:])) > 1.-1e-10
    for i in range(91):
        ik.observe(q, 10.+i/90.)
    assert ik.history_updates == 30 and ik.history_resets == 1
    history = np.array(ik.solver.history).copy()
    goal = _hands(origin, [.002, 0, 0])
    result = ik.solve(q, goal)
    assert result.success, result.reasons
    assert ik.last_pipeline_result.prior_status == 'used'
    np.testing.assert_array_equal(result.q_sdk[:15], q[:15])
    np.testing.assert_array_equal(result.q_sdk[29:], q[29:])
    np.testing.assert_array_equal(np.array(ik.solver.history), history)
    saved = ik.warm_start()
    for _ in range(3):
        failed = ik.solve(q, _hands(origin, [1., 0, 0]))
        assert not failed.success
        for actual, expected in zip(ik.warm_start(), saved):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.array(ik.solver.history), history)
    # Waist/legs change collision context but never torso-root arm FK.
    changed = q.copy(); changed[0] = .3; changed[6] += .05
    ik.lock_to(changed, preserve_warm_start=True)
    np.testing.assert_allclose(ik.forward(changed).left.position, origin.left.position, atol=1e-12)
    ik.observe(changed, 11.3)
    assert ik.history_resets == 2


def test_hlik_vr_loop_clutch_waist_arms_and_timeout(tmp_path):
    from igris_ik.realtime.robot_io import FakeRobot
    from igris_ik.realtime.vr_teleop import run_vr_teleop

    ik = HLIKTeleopIK(); q = ready_q(ik); zero = ik.forward(q)
    assert ik.check_configuration(q, zero).success
    ports = [_free_port() for _ in range(4)]
    state, cmd, vr = [f'tcp://127.0.0.1:{p}' for p in ports[:3]]
    robot = FakeRobot(state_bind=state, cmd_bind=cmd, q0=q, mode='ROBOT_STATE_WALK_LOW', tau_s=.03)
    stream = _FakeVrStream(vr, zero, hz=90.)
    stopped = threading.Event(); ready = threading.Event(); result = {}

    def send(target, enable):
        stream._frame = {**stream._build(target),
                         'buttons': {s: {'hand_trigger': float(enable)} for s in ('left', 'right')}}

    def run():
        try:
            result['summary'] = run_vr_teleop('127.0.0.1', ports[2], state_endpoint=state,
                cmd_endpoint=cmd, viser_port=ports[3], simulation=True, ik_backend='hlik',
                ready_event=ready, stop_event=stopped, log_dir=tmp_path, duration_s=25.)
        except BaseException as error:
            result['error'] = error

    def until(predicate, seconds=5.):
        deadline = time.monotonic()+seconds
        while not predicate():
            assert 'error' not in result, result
            assert time.monotonic() < deadline, result
            time.sleep(.02)

    send(zero, True)
    robot.start(); stream.start(); thread = threading.Thread(target=run); thread.start()
    try:
        assert ready.wait(15), result
        time.sleep(.3)
        assert robot._q_cmd is None
        send(zero, False); time.sleep(.2); send(zero, True)
        until(lambda: robot._q_cmd is not None)
        time.sleep(.2)
        # Rigid yaw turn changes only waist. No redundant arm solve/drift.
        initial_arm = robot.snapshot().q[15:29].copy()
        for degrees in np.linspace(0, 15, 16):
            send(_turned(zero, degrees), True); time.sleep(.035)
        until(lambda: robot.snapshot().q[0] < -.15)
        np.testing.assert_allclose(robot.snapshot().q[15:29], initial_arm, atol=.001)
        turn = _turned(zero, 15.)
        target = _hands(turn, Rotation.from_euler('z', np.deg2rad(15)).apply([.025, 0, 0]))
        send(target, True)
        until(lambda: np.max(abs(robot.snapshot().q[15:29]-initial_arm)) > .015)
        assert not robot._kp[3:15].any() and not robot._kp[29:].any()
        np.testing.assert_array_equal(robot.snapshot().q[3:15], q[3:15])
        np.testing.assert_allclose(robot._q_cmd[1:3], 0., atol=1e-6)
        # Release holds, and re-clutch at a displaced operator pose has no jump.
        send(target, False); time.sleep(.3)
        held = robot._q_cmd.copy()
        shifted = _hands(target, [.04, 0, 0])
        send(shifted, False); time.sleep(.2); send(shifted, True); time.sleep(.3)
        np.testing.assert_allclose(robot._q_cmd, held, atol=.002)
        # Stream loss holds and cannot resume just because fresh held-grip input returns.
        stream.stop(); time.sleep(.45)
        held = robot._q_cmd.copy()
        stream = _FakeVrStream(vr, shifted, hz=90.)
        send(_hands(shifted, [.04, 0, 0]), True); stream.start(); time.sleep(.4)
        np.testing.assert_allclose(robot._q_cmd, held, atol=.002)
    finally:
        stopped.set(); thread.join(8); stream.stop(); robot.stop()
    assert not thread.is_alive() and 'error' not in result, result
    summary = result['summary']
    assert summary['ik_backend'] == 'hlik' and summary['hlik']['solve_count'] > 0
    assert summary['waist_roll_pitch_rad'] == [0., 0.]
    assert summary['starts'] == 2
    assert summary['active_ik_joints'] == list(ik.model.active_joint_names)
    (tmp_path/'summary.json').write_text(json.dumps(summary, indent=2))
