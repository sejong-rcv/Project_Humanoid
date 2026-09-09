from dataclasses import replace
import json

import numpy as np
import pytest

from igris_ik.realtime.robot_control import ArmController, ControlConfig, VENDOR_SOFT_ARM_GAINS
from igris_ik.realtime.robot_io import RobotState
from igris_ik.realtime.zmq_source import parse_pose_message


def test_current_unity_pose_schema_and_grip_deadman():
    pose = {"pos": [0, 0, 0], "quat": [0, 0, 0, 1]}
    payload = dict(seq=1, t_capture=123., ee_frame="robot_base", left=pose, right=pose,
                   head=pose, buttons={"left": {"hand_trigger": .8}, "right": {"hand_trigger": .9}})
    parsed = parse_pose_message(json.dumps(payload))
    assert parsed.enable is True
    assert not parsed.stop
    assert parsed.t_capture_monotonic_ns is None
    payload["buttons"]["right"]["hand_trigger"] = .1
    assert parse_pose_message(json.dumps(payload)).enable is False
    payload["buttons"]["left"]["b"] = True
    assert parse_pose_message(json.dumps(payload)).stop
    payload["buttons"]["right"]["hand_trigger"] = float("nan")
    with pytest.raises(ValueError):
        parse_pose_message(json.dumps(payload))


def test_real_control_has_no_leg_gains_and_holds_on_orientation_source_or_mode_loss():
    state = RobotState(1, 10., None, "test", np.zeros(31), np.zeros(31), np.zeros(31),
                       "ROBOT_STATE_WALK_LOW")
    cfg = ControlConfig(arm_gains=VENDOR_SOFT_ARM_GAINS, hold_untracked=False,
                        required_robot_mode="ROBOT_STATE_WALK_LOW",
                        ik_orientation_gate_rad=.3, ik_relative_gate_m=.02, reference_timeout_s=.3)
    control = ArmController(cfg, np.full(31, -3), np.full(31, 3))
    for extra, reason in [({"ik_hand_orientation_error_rad": .4}, "ik_orientation"),
                          ({"ik_relative_error_m": .03}, "ik_relative"),
                          ({"reference_age_s": .4}, "reference_timeout"),
                          ({"reference_active": False}, "reference_released")]:
        control.arm(state)
        control.follow()
        cmd = control.tick(10., state, np.ones(14), **extra)
        np.testing.assert_array_equal(cmd.q, np.zeros(31))
        assert not np.any(cmd.kp[:15]) and not np.any(cmd.kd[29:])
        assert list(cmd.kinematic_modes) == [1] * 5
        assert control.last_trip == reason
    control.arm(state)
    control.follow()
    assert control.tick(10., replace(state, mode="ROBOT_STATE_HIGH_MOTION_STANDBY")) is None
    assert control.mode == "DISARMED"
    with pytest.raises(ValueError, match="mode"):
        control.arm(replace(state, mode="ROBOT_STATE_LOW"))
