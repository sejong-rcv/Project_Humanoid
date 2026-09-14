import json
import math

import pytest

from tow3_relay.pyroki_protocol import (
    ControlMessage,
    PalmMode,
    ProtocolError,
    StateMessage,
    TargetMessage,
    parse_worker_request,
    parse_worker_response,
)


def test_control_message_round_trips_parameters():
    message = ControlMessage(
        version=2,
        sequence=3,
        sent_at=4.5,
        mode=PalmMode.PALM_APPROACH,
        approach_gap_m=0.23,
        twist_angle_rad=0.4,
    )
    assert ControlMessage.from_json_line(message.to_json_line()) == message
    assert json.loads(message.to_json_line())["kind"] == "control"


def test_target_message_round_trips_fourteen_sdk_arm_positions():
    message = TargetMessage(
        version=2,
        sequence=7,
        sent_at=12.5,
        mode=PalmMode.PALM_TWIST,
        source_state_sequence=6,
        source_state_at=12.4,
        arm_q=tuple(float(i) for i in range(14)),
        approach_max_m=0.42,
        valid=True,
        reason="",
    )
    assert TargetMessage.from_json_line(message.to_json_line()) == message
    assert parse_worker_response(message.to_json_line()) == message


def test_state_message_round_trips_thirty_one_joints_and_imu():
    state = StateMessage(
        version=2,
        sequence=41,
        sent_at=10.25,
        joint_q=tuple(float(i) for i in range(31)),
        imu_wxyz=(1.0, 0.0, 0.0, 0.0),
    )
    assert parse_worker_request(state.to_json_line()) == state
    assert json.loads(state.to_json_line())["kind"] == "state"


def test_target_message_rejects_wrong_arm_width():
    with pytest.raises(ProtocolError, match="14"):
        TargetMessage(
            2, 7, 12.5, PalmMode.PALM_FACING, 6, 12.4,
            (0.0,), 0.42, True, "",
        ).to_json_line()


@pytest.mark.parametrize(
    "payload, match",
    [
        ({"kind": "control", "version": 1}, "version"),
        ({"kind": "control", "version": 2, "sequence": -1}, "sequence"),
        (
            {"kind": "control", "version": 2, "sequence": 0, "sent_at": math.nan},
            "finite",
        ),
    ],
)
def test_protocol_rejects_invalid_envelope(payload, match):
    with pytest.raises(ProtocolError, match=match):
        ControlMessage.from_json_line(json.dumps(payload) + "\n")


@pytest.mark.parametrize(
    "message",
    [
        StateMessage(2, 1, 1.0, tuple(0.0 for _ in range(30)), (1.0, 0.0, 0.0, 0.0)),
        StateMessage(2, 1, 1.0, tuple(0.0 for _ in range(31)), (1.0, 0.0, 0.0)),
        StateMessage(2, 1, 1.0, (math.nan,) + tuple(0.0 for _ in range(30)), (1.0, 0.0, 0.0, 0.0)),
        StateMessage(2, 1, 1.0, tuple(0.0 for _ in range(31)), (math.nan, 0.0, 0.0, 0.0)),
    ],
)
def test_state_message_rejects_wrong_width_and_non_finite_values(message):
    with pytest.raises(ProtocolError):
        message.to_json_line()


@pytest.mark.parametrize(
    "message, parser",
    [
        (
            StateMessage(2, 1, 1.0, tuple(0.0 for _ in range(31)), (1.0, 0.0, 0.0, 0.0)),
            StateMessage.from_json_line,
        ),
        (
            ControlMessage(2, 3, 4.5, PalmMode.PALM_APPROACH, 0.23, 0.4),
            ControlMessage.from_json_line,
        ),
        (
            TargetMessage(
                2, 7, 12.5, PalmMode.PALM_TWIST, 6, 12.4,
                tuple(float(i) for i in range(14)), 0.42, True, "",
            ),
            TargetMessage.from_json_line,
        ),
    ],
)
def test_message_kind_is_required_for_all_parsers(message, parser):
    payload = json.loads(message.to_json_line())
    del payload["kind"]
    with pytest.raises(ProtocolError, match="kind"):
        parser(json.dumps(payload) + "\n")


def test_worker_request_rejects_target_messages():
    target = TargetMessage(
        2, 7, 12.5, PalmMode.PALM_TWIST, 6, 12.4,
        tuple(float(i) for i in range(14)), 0.42, True, "",
    )
    with pytest.raises(ProtocolError, match="request"):
        parse_worker_request(target.to_json_line())


def test_worker_response_rejects_request_messages():
    control = ControlMessage(2, 3, 4.5, PalmMode.PALM_APPROACH, 0.23, 0.4)
    with pytest.raises(ProtocolError, match="response"):
        parse_worker_response(control.to_json_line())
