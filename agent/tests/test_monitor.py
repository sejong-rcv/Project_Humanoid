from dataclasses import replace

from robot_agent_monitor.config import DEMO_CONFIG
from robot_agent_monitor.contracts import MonitorStatus, Phase, ReasonCode
from robot_agent_monitor.monitor import RuleBasedMonitor, evaluate_run
from robot_agent_monitor.scenarios import (
    SCENARIO_NAMES,
    get_scenario_definition,
    make_scenario_source,
)
from robot_agent_monitor.sources import materialize_trace


def test_all_builtin_scenarios_match_external_expectations() -> None:
    for name in SCENARIO_NAMES:
        run = materialize_trace(make_scenario_source(name))
        final = evaluate_run(run)[-1]
        expected = get_scenario_definition(name).expected_final
        assert (
            final.phase,
            final.status,
            final.primary_reason,
            final.uncertain,
        ) == expected
        if final.status is not MonitorStatus.RUNNING:
            assert final.evidence


def test_stale_slip_is_reported_but_not_confirmed_as_failure() -> None:
    run = materialize_trace(make_scenario_source("slip"))
    stale_slip = replace(
        run.samples[-1],
        signals=replace(run.samples[-1].signals, sensor_age_s=0.60),
    )
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in run.samples[:-1]:
        monitor.evaluate(sample)
    result = monitor.evaluate(stale_slip)
    assert result.status is MonitorStatus.UNKNOWN
    assert result.primary_reason is ReasonCode.SENSOR_STALE
    assert "SLIP_SIGNAL_PRESENT_BUT_STALE" in result.findings
    assert result.evidence[0].to_dict() == {
        "rule": "sensor_stale",
        "values": {
            "active_skill": "LIFT_AND_HOLD",
            "sensor_age_s": 0.60,
            "stale_after_s": 0.50,
            "slip_detected": True,
        },
    }


def test_missing_required_signal_resets_hold_timer() -> None:
    run = materialize_trace(make_scenario_source("success"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in run.samples[:5]:
        monitor.evaluate(sample)
    missing_speed = replace(
        run.samples[5],
        signals=replace(run.samples[5].signals, vertical_speed_mps=None),
    )
    result = monitor.evaluate(missing_speed)
    assert result.phase is Phase.UNKNOWN
    assert result.primary_reason is ReasonCode.MISSING_REQUIRED_SIGNAL
    assert result.uncertain is True
    assert result.evidence[0].to_dict() == {
        "rule": "missing_required_signal",
        "values": {
            "active_skill": "LIFT_AND_HOLD",
            "missing": ["vertical_speed_mps"],
        },
    }


def test_terminal_failure_latches_on_later_samples() -> None:
    run = materialize_trace(make_scenario_source("slip"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    final = None
    for sample in run.samples:
        final = monitor.evaluate(sample)
    later = replace(run.samples[-1], seq=99, t_s=99.0)
    latched = monitor.evaluate(later)
    assert final is not None
    assert latched.status is MonitorStatus.FAILED
    assert latched.primary_reason is ReasonCode.SLIP_DETECTED
    assert latched.phase is final.phase


def test_stalled_and_unknown_results_can_recover() -> None:
    stalled_run = materialize_trace(make_scenario_source("lift_stall"))
    stalled_monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in stalled_run.samples:
        stalled_monitor.evaluate(sample)
    progressed = replace(
        stalled_run.samples[-1],
        seq=stalled_run.samples[-1].seq + 1,
        t_s=stalled_run.samples[-1].t_s + 1.0,
        signals=replace(stalled_run.samples[-1].signals, lift_delta_m=0.02),
    )
    assert stalled_monitor.evaluate(progressed).status is MonitorStatus.RUNNING

    stale_run = materialize_trace(make_scenario_source("sensor_stale"))
    stale_monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in stale_run.samples:
        stale_monitor.evaluate(sample)
    fresh = replace(
        stale_run.samples[-1],
        seq=stale_run.samples[-1].seq + 1,
        t_s=stale_run.samples[-1].t_s + 1.0,
        signals=replace(stale_run.samples[-1].signals, sensor_age_s=0.01),
    )
    assert stale_monitor.evaluate(fresh).status is MonitorStatus.RUNNING


def test_grasp_lost_at_target_retains_hold_phase() -> None:
    run = materialize_trace(make_scenario_source("success"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    for sample in run.samples[:4]:
        monitor.evaluate(sample)
    lost = replace(
        run.samples[4],
        signals=replace(run.samples[4].signals, bilateral_grasp_confirmed=False),
    )
    result = monitor.evaluate(lost)
    assert result.phase is Phase.HOLD
    assert result.status is MonitorStatus.FAILED
    assert result.primary_reason is ReasonCode.GRASP_LOST
    assert result.evidence[0].to_dict() == {
        "rule": "grasp_lost",
        "values": {
            "active_skill": "LIFT_AND_HOLD",
            "bilateral_grasp_confirmed": False,
            "lift_delta_m": 0.10,
            "target_lift_m": 0.10,
            "lift_tolerance_m": 0.005,
        },
    }


def test_setdown_before_hold_completion_fails() -> None:
    run = materialize_trace(make_scenario_source("success"))
    monitor = RuleBasedMonitor(DEMO_CONFIG)
    monitor.evaluate(run.samples[0])
    monitor.evaluate(run.samples[1])
    result = monitor.evaluate(run.samples[6])
    assert result.phase is Phase.SETDOWN
    assert result.status is MonitorStatus.FAILED
    assert result.primary_reason is ReasonCode.HOLD_NOT_COMPLETED
    assert result.evidence[0].to_dict() == {
        "rule": "premature_setdown",
        "values": {
            "active_skill": "SETDOWN_OBJECT",
            "hold_complete": False,
        },
    }


def test_demo_config_is_explicitly_non_safety_configuration() -> None:
    assert DEMO_CONFIG.version == "demo-v0"
    assert DEMO_CONFIG.demo_only is True
    assert DEMO_CONFIG.target_lift_m == 0.10
    assert DEMO_CONFIG.hold_duration_s == 10.0


def test_exact_lift_boundary_enters_hold() -> None:
    run = materialize_trace(make_scenario_source("success"))
    snapshots = evaluate_run(run)
    assert snapshots[4].phase is Phase.HOLD


def test_exact_stall_window_triggers_stall() -> None:
    final = evaluate_run(materialize_trace(make_scenario_source("lift_stall")))[-1]
    assert final.status is MonitorStatus.STALLED


def test_exact_hold_and_setdown_dwell_reach_done() -> None:
    snapshots = evaluate_run(materialize_trace(make_scenario_source("success")))
    assert snapshots[5].phase is Phase.HOLD
    assert snapshots[-1].status is MonitorStatus.DONE
    assert snapshots[-1].evidence[0].to_dict() == {
        "rule": "task_completed",
        "values": {
            "active_skill": "SETDOWN_OBJECT",
            "current_t_s": 16.0,
            "setdown_started_at": 15.0,
            "setdown_elapsed_s": 1.0,
            "setdown_stability_s": 1.0,
            "hold_complete": True,
            "support_contact": True,
            "grasp_released": True,
            "vertical_speed_mps": 0.0,
            "settled_vertical_speed_mps": 0.01,
        },
    }


def test_slip_and_stall_evidence_include_every_decision_operand() -> None:
    slip = evaluate_run(materialize_trace(make_scenario_source("slip")))[-1]
    assert slip.evidence[0].to_dict() == {
        "rule": "fresh_slip",
        "values": {
            "active_skill": "LIFT_AND_HOLD",
            "slip_detected": True,
            "sensor_age_s": 0.01,
            "stale_after_s": 0.50,
        },
    }

    stall = evaluate_run(materialize_trace(make_scenario_source("lift_stall")))[-1]
    assert stall.evidence[0].to_dict() == {
        "rule": "lift_stalled",
        "values": {
            "anchor_t_s": 2.0,
            "anchor_lift_delta_m": 0.0,
            "current_t_s": 4.0,
            "current_lift_delta_m": 0.004,
            "height_progress_m": 0.004,
            "target_lift_m": 0.10,
            "lift_tolerance_m": 0.005,
            "minimum_height_progress_m": 0.005,
            "stall_window_s": 2.0,
        },
    }


def test_lift_history_retains_only_the_stall_window() -> None:
    run = materialize_trace(make_scenario_source("lift_stall"))
    monitor = RuleBasedMonitor(replace(DEMO_CONFIG, target_lift_m=1_000.0))
    base = run.samples[2]
    for index in range(1_000):
        sample = replace(
            base,
            seq=index,
            t_s=float(index),
            signals=replace(base.signals, lift_delta_m=index * 0.01),
        )
        monitor.evaluate(sample)
    assert len(monitor._lift_history) <= 3
