from dataclasses import replace
import math

import pytest

from tow3_relay.waist import WaistController, WaistMode, WaistStateError


def test_yaw_toggle_reaches_positive_ninety_degrees_in_two_seconds(
        sample_lowcmd, fresh_lowstate):
    ctl = WaistController(
        (0, 1, 2), blend_seconds=0.8, max_state_age=0.5,
        yaw_turn_seconds=2.0, yaw_target_radians=math.pi / 2,
    )
    centered = replace(
        fresh_lowstate, received_at=10.0,
        joint_q=(0.0,) + fresh_lowstate.joint_q[1:],
    )

    ctl.toggle_yaw(10.0, centered)

    start = ctl.transform(10.0, sample_lowcmd)
    midpoint = ctl.transform(11.0, sample_lowcmd)
    end = ctl.transform(12.0, sample_lowcmd)
    assert start.motors[0].q == pytest.approx(0.0)
    assert midpoint.motors[0].q == pytest.approx(math.pi / 4)
    assert end.motors[0].q == pytest.approx(math.pi / 2)
    assert start.motors[0].dq == pytest.approx(0.0)
    assert end.motors[0].dq == pytest.approx(0.0)
    assert end.motors[1:] == sample_lowcmd.motors[1:]


def test_hold_overrides_yaw_then_release_restarts_two_second_turn(
        sample_lowcmd, fresh_lowstate):
    ctl = WaistController(
        (0, 1, 2), blend_seconds=0.8, max_state_age=0.5,
        yaw_turn_seconds=2.0, yaw_target_radians=math.pi / 2,
    )
    centered = replace(
        fresh_lowstate, received_at=10.0,
        joint_q=(0.0,) + fresh_lowstate.joint_q[1:],
    )
    held_q = 0.6

    ctl.toggle_yaw(10.0, centered)
    during_turn = replace(
        fresh_lowstate, received_at=11.0,
        joint_q=(held_q,) + fresh_lowstate.joint_q[1:],
    )
    ctl.press(11.0, during_turn)
    assert ctl.transform(11.5, sample_lowcmd).motors[0].q == pytest.approx(held_q)

    ctl.release(12.0, sample_lowcmd)

    midpoint = ctl.transform(13.0, sample_lowcmd)
    end = ctl.transform(14.0, sample_lowcmd)
    assert midpoint.motors[0].q == pytest.approx((held_q + math.pi / 2) / 2)
    assert end.motors[0].q == pytest.approx(math.pi / 2)


def test_second_yaw_toggle_returns_to_zero(sample_lowcmd, fresh_lowstate):
    ctl = WaistController(
        (0, 1, 2), blend_seconds=0.8, max_state_age=0.5,
        yaw_turn_seconds=2.0, yaw_target_radians=math.pi / 2,
    )
    turned = replace(
        fresh_lowstate, received_at=12.0,
        joint_q=(math.pi / 2,) + fresh_lowstate.joint_q[1:],
    )
    ctl.toggle_yaw(10.0, replace(turned, received_at=10.0, joint_q=(0.0,) + turned.joint_q[1:]))
    ctl.toggle_yaw(12.0, turned)

    assert ctl.transform(13.0, sample_lowcmd).motors[0].q == pytest.approx(math.pi / 4)
    assert ctl.transform(14.0, sample_lowcmd).motors[0].q == pytest.approx(0.0)


def test_yaw_toggle_mid_motion_reverses_from_actual_position(sample_lowcmd, fresh_lowstate):
    ctl = WaistController(
        (0, 1, 2), blend_seconds=0.8, max_state_age=0.5,
        yaw_turn_seconds=2.0, yaw_target_radians=math.pi / 2,
    )
    centered = replace(fresh_lowstate, received_at=10.0, joint_q=(0.0,) + fresh_lowstate.joint_q[1:])
    ctl.toggle_yaw(10.0, centered)
    halfway = replace(
        fresh_lowstate, received_at=11.0,
        joint_q=(math.pi / 4,) + fresh_lowstate.joint_q[1:],
    )

    ctl.toggle_yaw(11.0, halfway)

    assert ctl.transform(12.0, sample_lowcmd).motors[0].q == pytest.approx(math.pi / 8)
    assert ctl.transform(13.0, sample_lowcmd).motors[0].q == pytest.approx(0.0)


def test_pass_through_returns_equal_command(sample_lowcmd):
    ctl = WaistController((0, 1, 2), blend_seconds=0.8, max_state_age=0.5)
    assert ctl.transform(10.0, sample_lowcmd) == sample_lowcmd


def test_hold_changes_only_waist_q_and_dq(sample_lowcmd, fresh_lowstate):
    ctl = WaistController((0, 1, 2), blend_seconds=0.8, max_state_age=0.5)
    ctl.press(now=10.0, lowstate=fresh_lowstate)
    out = ctl.transform(10.1, sample_lowcmd)
    assert [m.q for m in out.motors[:3]] == [0.10, -0.20, 0.30]
    assert [m.dq for m in out.motors[:3]] == [0.0, 0.0, 0.0]
    assert out.motors[3:] == sample_lowcmd.motors[3:]
    assert out.header == sample_lowcmd.header
    assert out.kinematic_modes == sample_lowcmd.kinematic_modes
    for i in range(3):
        assert (out.motors[i].id, out.motors[i].tau, out.motors[i].kp, out.motors[i].kd) == (
            sample_lowcmd.motors[i].id, sample_lowcmd.motors[i].tau,
            sample_lowcmd.motors[i].kp, sample_lowcmd.motors[i].kd)


def test_stale_lowstate_rejects_hold(sample_lowcmd, stale_lowstate):
    ctl = WaistController((0, 1, 2), blend_seconds=0.8, max_state_age=0.5)
    with pytest.raises(WaistStateError, match="stale LowState"):
        ctl.press(now=10.0, lowstate=stale_lowstate)
    assert ctl.mode is WaistMode.PASS_THROUGH


def test_blend_has_continuous_boundaries(sample_lowcmd, fresh_lowstate):
    ctl = WaistController((0, 1, 2), blend_seconds=0.8, max_state_age=0.5)
    ctl.press(10.0, fresh_lowstate)
    ctl.release(11.0, sample_lowcmd)
    start = ctl.transform(11.0, sample_lowcmd)
    end = ctl.transform(11.8, sample_lowcmd)
    assert [m.q for m in start.motors[:3]] == pytest.approx([0.10, -0.20, 0.30])
    assert [m.dq for m in start.motors[:3]] == pytest.approx([0.0, 0.0, 0.0])
    assert end == sample_lowcmd
    assert ctl.mode is WaistMode.PASS_THROUGH


def test_repress_during_blend_captures_fresh_state(sample_lowcmd, fresh_lowstate):
    ctl = WaistController((0, 1, 2), blend_seconds=0.8, max_state_age=0.5)
    ctl.press(10.0, fresh_lowstate)
    ctl.release(10.1, sample_lowcmd)
    newer = replace(fresh_lowstate, received_at=10.2, joint_q=(0.4, 0.5, 0.6) + (0.0,) * 28)
    ctl.press(10.3, newer)
    out = ctl.transform(10.4, sample_lowcmd)
    assert [m.q for m in out.motors[:3]] == pytest.approx([0.4, 0.5, 0.6])
    assert ctl.mode is WaistMode.HOLD
