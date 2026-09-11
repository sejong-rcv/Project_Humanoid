import socket
import threading
import time

import numpy as np
import pytest

from tests.cuda import CUDA_AVAILABLE
from tests.test_vr_teleop_sim import _FakeVrStream, _free_port, _hands


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_bad_measured_pose_refuses_arm_without_ending_vr_loop(tmp_path, monkeypatch):
    from igris_ik import IKConfig, UpperBodyIK
    from igris_ik.realtime.robot_control import ArmController
    from igris_ik.realtime.robot_io import FakeRobot
    from igris_ik.realtime.vr_teleop import run_vr_teleop

    ports = [_free_port() for _ in range(4)]
    state, cmd, vr = [f'tcp://127.0.0.1:{p}' for p in ports[:3]]
    ik = UpperBodyIK(IKConfig())
    safe = ik.default_configuration().q_sdk.copy()
    safe[[15, 22]] = -.5; safe[[16, 23]] = [.4, -.4]; safe[[18, 25]] = -1.7
    bad = safe.copy(); bad[28] = .8
    robot = FakeRobot(state_bind=state, cmd_bind=cmd, q0=bad, mode='ROBOT_STATE_WALK_LOW')
    stream = _FakeVrStream(vr, ik.forward(safe))
    attempted = threading.Event(); stopped = threading.Event(); ready = threading.Event(); errors = []
    arm = ArmController.arm

    def observe_arm(self, measured):
        attempted.set()
        return arm(self, measured)

    monkeypatch.setattr(ArmController, 'arm', observe_arm)

    def send(enabled):
        frame = stream._build(ik.forward(safe))
        frame['buttons'] = {s: {'hand_trigger': float(enabled)} for s in ('left', 'right')}
        stream._frame = frame

    def run():
        try:
            run_vr_teleop('127.0.0.1', ports[2], state_endpoint=state, cmd_endpoint=cmd,
                         viser_port=ports[3], simulation=True, stop_event=stopped, ready_event=ready, log_dir=tmp_path)
        except BaseException as error:
            errors.append(error)

    send(False); robot.start(); stream.start(); thread = threading.Thread(target=run); thread.start()
    try:
        assert ready.wait(25), errors
        time.sleep(.3); send(True)
        assert attempted.wait(3)
        time.sleep(.2)
        assert thread.is_alive() and not errors, errors
        assert robot._q_cmd is None
        robot.jump([28], safe[28] - bad[28])
        time.sleep(.3)
        assert robot._q_cmd is None, 'valid measurement alone must not rearm a held grip'
        send(False); time.sleep(.2); send(True)
        deadline = time.monotonic() + 3
        while robot._q_cmd is None and not errors:
            assert time.monotonic() < deadline
            time.sleep(.05)
        assert not errors and robot._q_cmd is not None
    finally:
        stopped.set(); thread.join(timeout=5); stream.stop(); robot.stop()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("preserve_relative,arm_tracking,simulation,hold_waist", [(False, "off", False, False), (True, "off", False, False),
                                                            (False, "elbow", False, False), (True, "arm", False, False),
                                                            (False, "off", True, False), (False, "off", True, True)])
def test_real_entrypoint_clutch_and_optional_waist_hold(tmp_path, preserve_relative, arm_tracking, simulation, hold_waist):
    from igris_ik import IKConfig, UpperBodyIK
    from igris_ik.realtime.robot_io import FakeRobot
    from igris_ik.realtime.vr_teleop import run_vr_teleop

    ports = [_free_port() for _ in range(4)]
    state, cmd, vr = [f"tcp://127.0.0.1:{p}" for p in ports[:3]]
    ik = UpperBodyIK(IKConfig(waist_mode="fixed", neck_mode="fixed",
                                elbow_position_weight=.5 if arm_tracking != "off" else 0.))
    # The bent fixed hands collide in the old hanging-arm neutral, independently of
    # gains. Start every transport mode in the collision-free vendor ready pose.
    q0 = ik.default_configuration().q_sdk.copy()
    q0[[15, 22]] = -.5
    q0[[16, 23]] = [.4, -.4]
    q0[[18, 25]] = -1.7
    assert ik.check_configuration(q0, ik.forward(q0)).feasible
    zero = ik.forward(q0)
    robot = FakeRobot(state_bind=state, cmd_bind=cmd, q0=q0, mode="ROBOT_STATE_WALK_LOW", tau_s=.05)
    stream = _FakeVrStream(vr, zero)

    def send(target, enabled, *, body_valid=True):
        frame = stream._build(target)
        frame["buttons"] = {side: {"hand_trigger": float(enabled)} for side in ("left", "right")}
        if arm_tracking != "off":
            points = ik.arm_landmarks(q0)
            from igris_ik.assets import hand_tool_transforms
            from igris_ik.realtime.gravity import _matrix
            for i, (pose, transform) in enumerate(zip((target.left, target.right), hand_tool_transforms())):
                points[i, 2] = pose.position - _matrix(pose.wxyz) @ transform[:3, :3].T @ transform[:3, 3]
            frame["arms"] = dict(version=1, valid=body_valid, frame="robot_base",
                                 origin_id="test-origin", t_capture=time.time(),
                                 **{side: dict(zip(("shoulder", "elbow", "wrist"), points[i].tolist()))
                                    for i, side in enumerate(("left", "right"))})
        stream._frame = frame

    send(zero, True)  # held across startup must not enable
    result = {}
    feedback = []
    ready = threading.Event(); stopped = threading.Event()

    def run():
        try:
            result["summary"] = run_vr_teleop("127.0.0.1", ports[2], state_endpoint=state,
                                               cmd_endpoint=cmd, viser_port=ports[3],
                                               duration_s=32, log_dir=tmp_path, arm_tracking=arm_tracking,
                                               ready_event=ready, stop_event=stopped,
                                               simulation=simulation, hold_waist=hold_waist,
                                               **({"target_feedback": lambda seq, ik_result: feedback.append((seq, ik_result.success)),
                                                   "wrist_kp": 60. if hold_waist else 30.} if simulation else {}),
                                               **({"preserve_relative": True} if preserve_relative else {}))
        except BaseException as exc:
            result["error"] = exc

    robot.start()
    stream.start()
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert ready.wait(45), result  # CUDA warmup is separate from steady-state latency.
        time.sleep(1.)
        assert robot._q_cmd is None, "held-on-start must not arm"
        send(zero, False)
        time.sleep(.4)
        send(zero, True)
        deadline = time.monotonic() + 5
        while robot._q_cmd is None:
            assert time.monotonic() < deadline, result
            time.sleep(.05)
        assert not np.any(robot._kp[3:15]), "teleop must leave legs to WALK_LOW"
        assert np.all(robot._kp[:3] > 0), "waist either follows HMD coupled IK or holds"
        assert not np.any(robot._kp[29:]), "fixed grippers do not require neck commands"
        if simulation:
            np.testing.assert_allclose(robot._kp[[19, 20, 21, 26, 27, 28]], 60. if hold_waist else 30.)
        time.sleep(.5)
        expected_fixed = q0[:15].copy()
        if simulation:
            robot.jump([6], .08)  # balance motion must not trip the VR clutch
            expected_fixed[6] += .08
            time.sleep(.4)
        if hold_waist:
            robot.jump([1], .04)
            time.sleep(.8)
            np.testing.assert_allclose(robot.snapshot().q[:3], q0[:3], atol=.002)
        send(_hands(zero, [.03, 0, 0]), True)
        deadline = time.monotonic() + 5
        while np.max(np.abs(robot.snapshot().q[15:29] - q0[15:29])) < .01:
            assert time.monotonic() < deadline, result
            time.sleep(.05)
        if arm_tracking != "off":
            send(_hands(zero, [.03, 0, 0]), True, body_valid=False)
            time.sleep(.6)
            lost_hold = robot.snapshot().q.copy()
            send(_hands(zero, [.08, 0, 0]), True)
            time.sleep(.6)
            np.testing.assert_allclose(robot.snapshot().q, lost_hold, atol=.002)
        send(_hands(zero, [.03, 0, 0]), False)
        time.sleep(.6)
        held = robot.snapshot().q.copy()
        send(_hands(zero, [.25, 0, 0]), False)
        time.sleep(.6)
        np.testing.assert_allclose(robot.snapshot().q, held, atol=.002)
        fixed = slice(0, 15) if hold_waist else slice(3, 15)
        np.testing.assert_allclose(robot.snapshot().q[fixed], expected_fixed[fixed], atol=.002)
        stopped.set(); thread.join(timeout=25)
        assert not thread.is_alive()
        assert "error" not in result, result
        assert result["summary"]["starts"] == 1
        if simulation:
            assert any(accepted for _, accepted in feedback)
    finally:
        stopped.set(); stream.stop()
        thread.join(timeout=25)
        robot.stop()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize('arm_tracking', ['off', 'elbow', 'arm'])
def test_hmd_yaw_and_hands_reach_command_bridge_and_clutch_holds(tmp_path, arm_tracking):
    from igris_ik import IKConfig, UpperBodyIK
    from igris_ik.realtime.robot_io import FakeRobot
    from igris_ik.realtime.vr_teleop import run_vr_teleop

    ports = [_free_port() for _ in range(4)]
    state, cmd, vr = [f'tcp://127.0.0.1:{p}' for p in ports[:3]]
    ik = UpperBodyIK(IKConfig(waist_mode='ik', neck_mode='fixed', elbow_position_weight=.5))
    q0 = ik.default_configuration().q_sdk.copy()
    q0[[15,22]] = -.5
    q0[[16,23]] = [.4,-.4]
    q0[[18,25]] = -1.7
    zero = ik.forward(q0)
    robot = FakeRobot(state_bind=state, cmd_bind=cmd, q0=q0, mode='ROBOT_STATE_WALK_LOW', tau_s=.05)
    stream = _FakeVrStream(vr, zero)

    def send(q, enabled):
        target = ik.forward(q)
        frame = stream._build(target)
        frame['buttons'] = {side: {'hand_trigger': float(enabled)} for side in ('left','right')}
        points = ik.arm_landmarks(q)
        frame['arms'] = dict(version=1, valid=True, frame='robot_base', origin_id='yaw-test',
                            t_capture=time.time(), **{side: dict(zip(('shoulder','elbow','wrist'), points[i].tolist()))
                                                    for i, side in enumerate(('left','right'))})
        stream._frame = frame
        return target

    errors = []
    ready = threading.Event(); stopped = threading.Event()
    def run():
        try:
            run_vr_teleop('127.0.0.1', ports[2], state_endpoint=state, cmd_endpoint=cmd,
                         viser_port=ports[3], duration_s=32, simulation=True,
                         ready_event=ready, stop_event=stopped,
                         arm_tracking=arm_tracking, log_dir=tmp_path)
        except BaseException as exc:
            errors.append(exc)
    send(q0, False)
    robot.start(); stream.start()
    thread = threading.Thread(target=run); thread.start()
    try:
        assert ready.wait(45), errors
        time.sleep(1)
        send(q0, True)
        deadline = time.monotonic()+5
        while robot._q_cmd is None:
            assert time.monotonic()<deadline, errors
            time.sleep(.05)
        time.sleep(.5)
        goal = q0.copy()
        for yaw in np.linspace(0., -np.pi/4, 80):
            goal[0] = q0[0]+yaw
            target = send(goal, True)
            time.sleep(.05)
        time.sleep(1)
        actual = robot.snapshot().q
        assert abs(actual[0]-goal[0]) < .025, (actual[:3], goal[:3])
        measured = ik.forward(actual)
        assert np.linalg.norm(measured.left.position-target.left.position)<.025
        assert np.linalg.norm(measured.right.position-target.right.position)<.025
        assert not np.any(robot._kp[3:15]) and not np.any(robot._kp[29:])
        for yaw in np.linspace(-np.pi/4, np.pi/4, 100):
            goal[0] = q0[0]+yaw
            target = send(goal, True)
            time.sleep(.07)  # New hand EE needs ~0.12 m/s, below the 0.15 m/s limiter.
        time.sleep(.8)
        actual = robot.snapshot().q
        assert abs(actual[0]-goal[0]) < .025, (actual[:3], goal[:3])
        measured = ik.forward(actual)
        assert np.linalg.norm(measured.left.position-target.left.position)<.025
        assert np.linalg.norm(measured.right.position-target.right.position)<.025
        send(goal, False); time.sleep(.5)
        held = robot.snapshot().q.copy()
        goal[0] += .2
        send(goal, False); time.sleep(.5)
        np.testing.assert_allclose(robot.snapshot().q, held, atol=.002)
        send(goal, True); time.sleep(.8)  # new HMD zero must preserve held waist
        assert abs(robot.snapshot().q[0]-held[0]) < .015
    finally:
        stopped.set(); stream.stop(); thread.join(timeout=25); robot.stop()
    assert not errors, errors
