from robot_agent_monitor.contracts import MonitorStatus, Phase, ReasonCode
from robot_agent_monitor.scenarios import (
    SCENARIO_NAMES,
    get_scenario_definition,
    make_scenario_source,
)
from robot_agent_monitor.sources import materialize_trace


EXPECTED = {
    "success": (Phase.DONE, MonitorStatus.DONE, ReasonCode.TASK_COMPLETED, False),
    "lift_stall": (
        Phase.LIFT,
        MonitorStatus.STALLED,
        ReasonCode.LIFT_STALLED,
        False,
    ),
    "slip": (Phase.LIFT, MonitorStatus.FAILED, ReasonCode.SLIP_DETECTED, False),
    "sensor_stale": (
        Phase.UNKNOWN,
        MonitorStatus.UNKNOWN,
        ReasonCode.SENSOR_STALE,
        True,
    ),
}


def test_scenario_catalog_is_exact_and_expectations_are_external() -> None:
    assert SCENARIO_NAMES == ("success", "lift_stall", "slip", "sensor_stale")
    assert {
        name: get_scenario_definition(name).expected_final for name in SCENARIO_NAMES
    } == EXPECTED
    for name in SCENARIO_NAMES:
        for sample in materialize_trace(make_scenario_source(name)).samples:
            assert "expected" not in sample.to_dict()


def test_success_uses_virtual_time_for_hold_and_setdown_dwell() -> None:
    run = materialize_trace(make_scenario_source("success"))
    assert run.samples[-1].t_s >= 16.0
    assert len(run.samples) < 20
