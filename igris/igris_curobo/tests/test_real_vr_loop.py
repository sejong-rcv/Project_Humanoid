import socket
import threading
import time

import numpy as np
import pytest

from tests.cuda import CUDA_AVAILABLE
from tests.test_vr_teleop_sim import _FakeVrStream, _free_port, _hands


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("preserve_relative,arm_tracking,simulation", [(False, "off", False), (True, "off", False),
                                                            (False, "elbow", False), (True, "arm", False),
                                                            (False, "off", True)])
def test_real_entrypoint_clutch_moves_only_arms_and_holds_after_release(tmp_path, preserve_relative, arm_tracking, simulation):
    from igris_ik import IKConfig, UpperBodyIK
    from igris_ik.realtime.robot_io import FakeRobot
    from igris_ik.realtime.vr_teleop import run_vr_teleop

    ports = [_free_port() for _ in range(4)]
    state, cmd, vr = [f"tcp://127.0.0.1:{p}" for p in ports[:3]]
    ik = UpperBodyIK(IKConfig(waist_mode="fixed", neck_mode="fixed",
                                elbow_position_weight=.5 if arm_tracking != "off" else 0.))
    q0 = ik.default_configuration().q_sdk
    zero = ik.forward(q0)
    robot = FakeRobot(state_bind=state, cmd_bind=cmd, mode="ROBOT_STATE_WALK_LOW", tau_s=.05)
    stream = _FakeVrStream(vr, zero)

    def send(target, enabled, *, body_valid=True):
        stream.set_targets(target)
        stream._frame["buttons"] = {side: {"hand_trigger": float(enabled)} for side in ("left", "right")}
        if arm_tracking != "off":
            points = ik.arm_landmarks(q0)
            points[0, 2], points[1, 2] = target.left.position, target.right.position
            stream._frame["arms"] = dict(version=1, valid=body_valid, frame="robot_base",
                                         origin_id="test-origin", t_capture=time.time(),
                                         **{side: dict(zip(("shoulder", "elbow", "wrist"), points[i].tolist()))
                                            for i, side in enumerate(("left", "right"))})

    send(zero, True)  # held across startup must not enable
    result = {}

    def run():
        try:
            result["summary"] = run_vr_teleop("127.0.0.1", ports[2], state_endpoint=state,
                                               cmd_endpoint=cmd, viser_port=ports[3],
                                               duration_s=22, log_dir=tmp_path, arm_tracking=arm_tracking,
                                               simulation=simulation,
                                               **({"preserve_relative": True} if preserve_relative else {}))
        except BaseException as exc:
            result["error"] = exc

    robot.start()
    stream.start()
    thread = threading.Thread(target=run)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                with socket.create_connection(("127.0.0.1", ports[3]), timeout=.1):
                    break
            except OSError:
                assert time.monotonic() < deadline, result
                time.sleep(.1)
        time.sleep(1.)
        assert robot._q_cmd is None, "held-on-start must not arm"
        send(zero, False)
        time.sleep(.4)
        send(zero, True)
        deadline = time.monotonic() + 5
        while robot._q_cmd is None:
            assert time.monotonic() < deadline, result
            time.sleep(.05)
        assert not np.any(robot._kp[:15]), "teleop must leave balance joints to WALK_LOW"
        assert not np.any(robot._kp[29:]), "fixed grippers do not require neck commands"
        time.sleep(.5)
        expected_fixed = q0[:15].copy()
        if simulation:
            robot.jump([6], .08)  # balance motion must not trip the VR clutch
            expected_fixed[6] += .08
            time.sleep(.4)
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
        np.testing.assert_array_equal(robot.snapshot().q[:15], expected_fixed)
        thread.join(timeout=25)
        assert not thread.is_alive()
        assert "error" not in result, result
        assert result["summary"]["starts"] == 1
    finally:
        stream.stop()
        thread.join(timeout=25)
        robot.stop()
