from dataclasses import replace
import math

import pytest

from tow3_relay.palm_authority import AButtonClassifier, PalmAuthorityController
from tow3_relay.pyroki_protocol import PalmMode, TargetMessage


class FakeLink:
    def __init__(self, connected=True):
        self.connected = connected
        self.sent = []

    def send_control(self, message):
        self.sent.append(message)


def target(
        sequence, mode, *, q=0.5, now=10.0, maximum=0.40, valid=True,
        source_state_sequence=0, source_state_at=None):
    return TargetMessage(
        2, sequence, now, mode, source_state_sequence,
        now if source_state_at is None else source_state_at,
        tuple(q + 0.01 * index for index in range(14)),
        maximum, valid, "" if valid else "ik_failed",
    )


def controller(config, link=None, *, latest_state_sequence=0):
    palm = PalmAuthorityController(config.pyroki, link or FakeLink())
    palm.set_latest_state_sequence(latest_state_sequence)
    return palm


def test_single_a_is_delayed_until_double_click_window():
    clicks = AButtonClassifier(0.35)
    clicks.press(1.0)
    assert clicks.poll(1.34) is None
    assert clicks.poll(1.35) == "single"
    assert clicks.poll(2.0) is None


def test_second_a_within_window_emits_double_once():
    clicks = AButtonClassifier(0.35)
    clicks.press(1.0)
    clicks.press(1.2)
    assert clicks.poll(1.2) == "double"
    assert clicks.poll(2.0) is None


def test_facing_request_transfers_only_after_matching_valid_target(config):
    link = FakeLink()
    palm = controller(config, link)
    assert palm.activate_facing(10.0)
    assert palm.mode is PalmMode.TOW3
    assert palm.requested_mode is PalmMode.PALM_FACING

    assert not palm.accept_target(target(0, PalmMode.PALM_APPROACH), 10.0)
    assert palm.mode is PalmMode.TOW3
    assert palm.accept_target(target(0, PalmMode.PALM_FACING), 10.0)
    assert palm.mode is PalmMode.PALM_FACING
    assert palm.approach_gap_m == pytest.approx(0.40)


def test_facing_request_is_rejected_without_worker(config):
    palm = controller(config, FakeLink(connected=False))
    assert not palm.activate_facing(10.0)
    assert palm.requested_mode is None
    assert palm.mode is PalmMode.TOW3


def test_authority_controls_use_protocol_version_two(config, sample_lowcmd):
    link = FakeLink()
    palm = controller(config, link)
    assert palm.activate_facing(10.0)
    assert palm.accept_target(target(0, PalmMode.PALM_FACING), 10.0)

    palm.return_to_tow3(11.0, sample_lowcmd)

    assert [message.version for message in link.sent] == [2, 2]


def test_target_rejects_future_source_state_sequence(config):
    palm = controller(config, latest_state_sequence=8)
    assert palm.activate_facing(10.0)

    assert not palm.accept_target(
        target(0, PalmMode.PALM_FACING, source_state_sequence=9), 10.0,
    )
    assert palm.mode is PalmMode.TOW3


def test_target_rejects_stale_source_state_timestamp(config):
    palm = controller(config, latest_state_sequence=8)
    assert palm.activate_facing(10.0)

    assert not palm.accept_target(
        target(
            0,
            PalmMode.PALM_FACING,
            source_state_sequence=8,
            source_state_at=9.49,
        ),
        10.0,
    )
    assert palm.mode is PalmMode.TOW3


def test_target_accepts_fresh_immediately_preceding_source_state(config):
    palm = controller(config, latest_state_sequence=8)
    assert palm.activate_facing(10.0)

    assert palm.accept_target(
        target(
            0,
            PalmMode.PALM_FACING,
            source_state_sequence=7,
            source_state_at=9.6,
        ),
        10.0,
    )
    assert palm.mode is PalmMode.PALM_FACING


def test_target_rejects_stale_send_time_after_matching_source_state(config):
    palm = controller(config, latest_state_sequence=8)
    assert palm.activate_facing(10.0)

    assert not palm.accept_target(
        target(
            0,
            PalmMode.PALM_FACING,
            now=9.49,
            source_state_sequence=8,
            source_state_at=9.8,
        ),
        10.0,
    )
    assert palm.mode is PalmMode.TOW3


def test_target_rejects_invalid_solution_after_matching_source_state(config):
    palm = controller(config, latest_state_sequence=8)
    assert palm.activate_facing(10.0)

    assert not palm.accept_target(
        target(
            0,
            PalmMode.PALM_FACING,
            source_state_sequence=8,
            valid=False,
        ),
        10.0,
    )
    assert palm.mode is PalmMode.TOW3


def test_fresh_response_uses_a_fresh_solver_source_state(config):
    palm = controller(config)
    palm.activate_facing(10.0)
    captured = target(0, PalmMode.PALM_FACING, now=10.0)
    response = TargetMessage(
        captured.version, captured.sequence, 20.0, captured.mode,
        captured.source_state_sequence, 20.0, captured.arm_q, captured.approach_max_m,
        captured.valid, captured.reason,
    )
    assert palm.accept_target(response, 20.1)
    assert palm.mode is PalmMode.PALM_FACING


def test_double_click_cycles_approach_and_twist_after_valid_targets(config):
    palm = controller(config)
    palm.activate_facing(10.0)
    palm.accept_target(target(0, PalmMode.PALM_FACING), 10.0)

    assert palm.cycle_mode(11.0)
    assert palm.requested_mode is PalmMode.PALM_APPROACH
    palm.accept_target(target(1, PalmMode.PALM_APPROACH, now=11.0), 11.0)
    assert palm.mode is PalmMode.PALM_APPROACH

    palm.cycle_mode(12.0)
    palm.accept_target(target(2, PalmMode.PALM_TWIST, now=12.0), 12.0)
    assert palm.mode is PalmMode.PALM_TWIST

    palm.cycle_mode(13.0)
    palm.accept_target(target(3, PalmMode.PALM_APPROACH, now=13.0), 13.0)
    assert palm.mode is PalmMode.PALM_APPROACH


def test_joystick_integrates_gap_and_twist_with_clamps(config):
    link = FakeLink()
    palm = controller(config, link)
    palm.activate_facing(10.0)
    palm.accept_target(target(0, PalmMode.PALM_FACING, maximum=0.20), 10.0)
    palm.cycle_mode(10.0)
    palm.accept_target(target(1, PalmMode.PALM_APPROACH, maximum=0.20), 10.0)

    palm.update_joystick(-1.0, 11.0)
    assert palm.approach_gap_m == pytest.approx(0.20)
    palm.update_joystick(-1.0, 20.0)
    assert palm.approach_gap_m == pytest.approx(0.196)

    palm.cycle_mode(20.0)
    twist_sequence = link.sent[-1].sequence
    palm.accept_target(
        target(twist_sequence, PalmMode.PALM_TWIST, now=20.0, maximum=0.20),
        20.0,
    )
    palm.update_joystick(1.0, 21.0)
    assert palm.twist_angle_rad == pytest.approx(math.radians(6.0))
    palm.accept_target(target(link.sent[-1].sequence, PalmMode.PALM_TWIST, now=21.), 21.)
    palm.update_joystick(1.0, 30.0)
    assert palm.twist_angle_rad == pytest.approx(math.radians(12.0))
    for step in range(100):
        palm.accept_target(target(link.sent[-1].sequence, PalmMode.PALM_TWIST, now=30.1+step*.1), 30.1+step*.1)
        palm.update_joystick(1.0, 30.1 + step * .1)
    assert palm.twist_angle_rad == pytest.approx(math.pi / 2)


def test_best_effort_rebases_input_at_accepted_angle(config):
    palm = controller(config)
    palm.mode = PalmMode.PALM_TWIST
    palm.twist_angle_rad = .4
    palm.update_joystick(1, 10.)
    request = palm.link.sent[-1]
    palm.update_joystick(1, 10.1)
    assert palm.twist_angle_rad == pytest.approx(.4)
    result = replace(target(request.sequence, PalmMode.PALM_TWIST, now=10.2),
                     requested_twist_angle_rad=.4, applied_twist_angle_rad=.2,
                     limit_reason="self_collision")
    assert palm.accept_target(result, 10.2)
    assert palm.twist_angle_rad == .2
    assert palm.twist_limit_reason == "self_collision"
    palm.update_joystick(-1, 10.3)
    assert palm.link.sent[-1].twist_angle_rad < .2


def test_held_joystick_cannot_overwrite_double_a_transition(config):
    palm = controller(config)
    palm.mode = PalmMode.PALM_APPROACH
    palm.approach_gap_m = .3
    palm.approach_max_m = .4
    palm.cycle_mode(10.)
    seq = palm.link.sent[-1].sequence
    palm.update_joystick(-1, 10.1)
    assert palm.requested_mode is PalmMode.PALM_TWIST
    assert len(palm.link.sent) == 1
    assert palm.accept_target(target(seq, PalmMode.PALM_TWIST, now=10.15), 10.15)
    assert palm.mode is PalmMode.PALM_TWIST


def test_slow_response_is_accepted_and_only_latest_joystick_value_is_sent(config):
    palm = controller(config)
    palm.mode = PalmMode.PALM_APPROACH
    palm.approach_gap_m = .3
    palm.approach_max_m = .4
    palm.update_joystick(-1, 10.)
    first = palm.link.sent[-1]
    palm.update_joystick(-1, 10.1)
    palm.update_joystick(1, 10.2)
    assert len(palm.link.sent) == 1
    palm.update_joystick(0, 10.21)
    assert palm.accept_target(target(first.sequence, PalmMode.PALM_APPROACH, now=10.25), 10.25)
    assert len(palm.link.sent) == 2
    assert palm.link.sent[-1].approach_gap_m == pytest.approx(.3)
    gap = palm.approach_gap_m
    palm.update_joystick(-1, 20.)
    assert palm.approach_gap_m == gap


def test_missing_response_expires_and_flushes_latest_input(config):
    palm = controller(config)
    palm.mode = PalmMode.PALM_APPROACH
    palm.approach_max_m = .4
    palm.update_joystick(1, 10.)
    palm.update_joystick(1, 10.1)
    palm.tick(12.1)
    assert len(palm.link.sent) == 2


def test_merge_changes_only_arm_q_and_dq(sample_lowcmd, config):
    palm = controller(config)
    palm.activate_facing(10.0)
    solution = target(0, PalmMode.PALM_FACING, q=1.0)
    palm.accept_target(solution, 10.0)

    out = palm.transform(10.1, sample_lowcmd)

    expected = dict(zip(range(15, 29), solution.arm_q))
    for before, after in zip(sample_lowcmd.motors, out.motors):
        if before.id in expected:
            assert after.q == pytest.approx(expected[before.id])
            assert after.dq == 0.0
        else:
            assert after == before
        assert (after.tau, after.kp, after.kd) == (before.tau, before.kp, before.kd)
    assert out.header == sample_lowcmd.header
    assert out.kinematic_modes == sample_lowcmd.kinematic_modes


def test_entry_blends_and_b_uses_current_output_not_final_ik(sample_lowcmd, config):
    palm = controller(config)
    palm.activate_facing(10.)
    palm.accept_target(target(0, PalmMode.PALM_FACING, q=1.), 10.)
    initial = replace(sample_lowcmd, motors=tuple(replace(m, q=0., dq=0.) for m in sample_lowcmd.motors))
    palm.begin_entry(10., initial)
    assert not palm.cycle_mode(10.1)
    assert palm.transform(10., initial).motors[15].q == pytest.approx(0.)
    half = palm.transform(10.4, initial)
    assert half.motors[15].q == pytest.approx(.5)
    palm.return_to_tow3(10.4, initial)
    assert palm.transform(10.4, initial).motors[15].q == pytest.approx(.5)
    assert palm.transform(10.4, initial).motors[15].dq == pytest.approx(half.motors[15].dq)
    assert palm.transform(11.21, initial) == initial


def test_stale_link_holds_last_arm_target(sample_lowcmd, config):
    palm = controller(config)
    palm.activate_facing(10.0)
    solution = target(0, PalmMode.PALM_FACING, q=0.7)
    palm.accept_target(solution, 10.0)

    out = palm.transform(11.0, sample_lowcmd)
    assert [motor.q for motor in out.motors[15:29]] == pytest.approx(solution.arm_q)
    assert [motor.dq for motor in out.motors[15:29]] == [0.0] * 14


def test_b_blends_from_pyroki_to_live_tow3_in_point_eight_seconds(
        sample_lowcmd, config):
    palm = controller(config)
    palm.activate_facing(10.0)
    solution = target(0, PalmMode.PALM_FACING, q=1.0)
    palm.accept_target(solution, 10.0)
    live = replace(
        sample_lowcmd,
        motors=tuple(
            replace(motor, dq=0.0) if 15 <= motor.id <= 28 else motor
            for motor in sample_lowcmd.motors
        ),
    )
    palm.return_to_tow3(11.0, live)
    assert palm.mode is PalmMode.RETURN_BLEND

    start = palm.transform(11.0, live)
    midpoint = palm.transform(11.4, live)
    end = palm.transform(11.8, live)
    assert start.motors[15].q == pytest.approx(solution.arm_q[0])
    assert midpoint.motors[15].q == pytest.approx(
        (solution.arm_q[0] + live.motors[15].q) / 2.0
    )
    assert end == live
    assert palm.mode is PalmMode.TOW3
