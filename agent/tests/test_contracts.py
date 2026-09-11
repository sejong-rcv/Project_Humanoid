import math

import pytest

from robot_agent_monitor.contracts import (
    ActiveSkill,
    MonitorStatus,
    Phase,
    ReasonCode,
    TraceLoadError,
    parse_trace_sample,
)


def valid_payload() -> dict[str, object]:
    return {
        "schema_version": "0.1",
        "run_id": "run-1",
        "data_origin": "SYNTHETIC",
        "source_id": "test:run-1",
        "seq": 0,
        "t_s": 0.0,
        "active_skill": "LIFT_AND_HOLD",
        "signals": {
            "sensor_age_s": 0.01,
            "lift_delta_m": 0.0,
            "vertical_speed_mps": 0.0,
            "bilateral_grasp_confirmed": True,
            "slip_detected": False,
            "future_signal": 17,
        },
        "future_top_level": "kept",
    }


def test_parse_sample_preserves_unknown_fields() -> None:
    sample = parse_trace_sample(valid_payload(), line_number=3)
    assert sample.active_skill is ActiveSkill.LIFT_AND_HOLD
    assert sample.signals.extra == {"future_signal": 17}
    assert sample.extra == {"future_top_level": "kept"}
    assert sample.to_dict()["signals"]["future_signal"] == 17


@pytest.mark.parametrize("bad_value", [1, 0, "true"])
def test_boolean_signal_requires_json_boolean(bad_value: object) -> None:
    payload = valid_payload()
    payload["signals"]["slip_detected"] = bad_value  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="slip_detected"):
        parse_trace_sample(payload, line_number=4)


@pytest.mark.parametrize("bad_value", [-0.01, math.inf, math.nan])
def test_sensor_age_must_be_finite_and_non_negative(bad_value: float) -> None:
    payload = valid_payload()
    payload["signals"]["sensor_age_s"] = bad_value  # type: ignore[index]
    with pytest.raises(TraceLoadError, match="sensor_age_s"):
        parse_trace_sample(payload)


def test_contract_enums_match_public_strings() -> None:
    assert ActiveSkill.LIFT_AND_HOLD.value == "LIFT_AND_HOLD"
    assert Phase.UNKNOWN.value == "UNKNOWN"
    assert MonitorStatus.STALLED.value == "STALLED"
    assert ReasonCode.TASK_COMPLETED.value == "TASK_COMPLETED"
