"""CPU-only regressions; import owned files without package/control imports."""

from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analyze_tow_load_shadow.py"
spec = importlib.util.spec_from_file_location("analyze_tow_load_shadow_test", SCRIPT)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
shadow = replay.shadow


def assess(**changes):
    inputs = dict(q_previous_reference=1.0, q_candidate=1.01, q_measured=0.0,
                  tau_est=30.0, kp=100.0, band=shadow.ExploratoryBand(10.0, 20.0),
                  state_age_s=.01, max_state_age_s=.1, valid=True,
                  coupling="serial_provisional", axis_index=17, mode="tow3")
    inputs.update(changes)
    return shadow.assess_increment(**inputs)


@pytest.mark.parametrize("sign", [-1, 1])
def test_large_static_support_error_is_exactly_untouched(sign):
    result = assess(q_previous_reference=100.0 * sign, q_candidate=100.0 * sign,
                    q_measured=-100.0 * sign, tau_est=1000.0 * sign)
    assert result.proposed_reference == 100.0 * sign
    assert result.candidate_delta == result.proposed_delta == 0
    assert result.scale == 1 and result.eligible and not result.unknown
    assert result.reason == result.load_observation == "high_load_hold_not_relieved"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("tau", [0, 9, 10])
def test_building_load_below_or_at_onset_passes_exactly(sign, tau):
    candidate = sign * 123.456789
    result = assess(q_previous_reference=sign * .1, q_candidate=candidate,
                    tau_est=sign * tau)
    assert result.proposed_reference == candidate
    assert result.proposed_delta == result.candidate_delta
    assert result.scale == 1 and result.eligible


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("tau,scale", [(15, .5), (20, 0), (30, 0)])
def test_only_high_aligned_worsening_is_attenuated(sign, tau, scale):
    result = assess(q_previous_reference=sign, q_candidate=sign * 1.1,
                    tau_est=sign * tau)
    assert result.eligible and not result.unknown
    assert result.scale == scale
    assert result.proposed_delta == pytest.approx(result.candidate_delta * scale)
    assert result.proposed_reference == pytest.approx(sign + scale * sign * .1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_same_sign_unloading_passes_exactly(sign):
    result = assess(q_previous_reference=sign, q_candidate=sign * .99, tau_est=30 * sign)
    assert result.reason == "same_sign_unloading_proxy"
    assert result.proposed_reference == sign * .99 and result.scale == 1


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("candidate,reason", [(-.1, "ambiguous_sign_crossing"),
                                             (0, "ambiguous_sign_crossing"),
                                             (.5, "ambiguous_nominal_zero_crossing")])
def test_crossing_or_overshoot_is_unassessed(sign, candidate, reason):
    result = assess(q_previous_reference=sign, q_candidate=sign * candidate, tau_est=sign * 30)
    assert result.reason == reason
    assert result.unknown and not result.eligible
    assert result.proposed_reference == sign * candidate and result.scale == 1


@pytest.mark.parametrize("changes,reason", [
    ({"q_measured": None}, "invalid_or_missing_scalar"),
    ({"tau_est": float("nan")}, "invalid_or_missing_scalar"),
    ({"tau_est": float("inf")}, "invalid_or_missing_scalar"),
    ({"kp": -1}, "nonpositive_gain_unassessed"),
    ({"kp": 0}, "nonpositive_gain_unassessed"),
    ({"kp": None}, "invalid_or_missing_scalar"),
    ({"kp": float("inf")}, "invalid_or_missing_scalar"),
    ({"state_age_s": None}, "invalid_or_missing_freshness"),
    ({"state_age_s": -1}, "invalid_or_missing_freshness"),
    ({"state_age_s": .2}, "stale_state"),
    ({"max_state_age_s": float("nan")}, "invalid_or_missing_freshness"),
    ({"valid": False}, "invalid_or_unknown_validity"),
    ({"coupling": "unknown"}, "direction_mapping_unassessed"),
    ({"tau_est": -30}, "torque_error_sign_unassessed"),
    ({"q_measured": 1}, "torque_error_sign_unassessed"),
    ({"mode": "unknown"}, "mode_unknown"),
])
def test_missing_stale_invalid_and_unsupported_are_not_assessed(changes, reason):
    result = assess(**changes)
    assert result.reason == reason and result.unknown and not result.eligible
    assert result.proposed_reference == 1.01 and result.scale == 1


@pytest.mark.parametrize("index", [20, 21, 27, 28])
def test_coupled_wrists_cannot_be_enabled_by_serial_metadata(index):
    result = assess(axis_index=index)
    assert result.reason == "coupled_pjs_unassessed"
    assert not result.eligible and result.unknown and result.observed_abs_tau == 30


def test_non_tow_mode_passes_without_assessment():
    result = assess(mode="ready")
    assert result.reason == "non_tow_mode_not_assessed"
    assert result.proposed_reference == 1.01 and not result.eligible


def test_invalid_reference_is_unknown_not_zero():
    result = assess(q_candidate=float("nan"))
    assert result.proposed_reference is None
    assert result.candidate_delta is None and result.scale is None


def test_direction_underflow_is_unknown_and_not_unloading():
    result = assess(q_previous_reference=0., q_candidate=1e-200,
                    q_measured=-1., kp=1e-200)
    assert result.reason == "direction_proxy_underflow" and result.unknown
    assert result.scale == 1 and result.proposed_reference == 1e-200


def test_unrepresentable_integer_is_invalid():
    result = assess(kp=10**1000)
    assert result.reason == "invalid_or_missing_scalar" and result.unknown


@pytest.mark.parametrize("onset,full", [(10, 10), (-1, 10), (20, 10), (0, float("inf"))])
def test_bands_are_explicit_and_validated(onset, full):
    with pytest.raises(ValueError):
        shadow.ExploratoryBand(onset, full)


def record(stream, t, data, frame="writer"):
    return dict(schema="igris-observation-jsonl", schema_version=1,
                record_type="sample", stream=stream, host_receive_monotonic_ns=t,
                host_write_monotonic_ns=t + 1, source_header=dict(frame_id=frame), data=data)


def state(t, tau=30, status=0):
    entries = [dict(index=i, q=0., tau_est=tau, status_bits=status) for i in range(15, 29)]
    return record("lowstate", t, dict(joint_states=entries, motor_states=deepcopy(entries)))


def command(t, q=1., frame="writer", kp=100.):
    return record("lowcmd_in", t, dict(command=dict(q=[q]*31, kp=[kp]*31, kd=[1.]*31,
                                                   dq=[0.]*31, tau=[0.]*31,
                                                   motor_ids=list(range(31)), kinematic_modes=[1]*5)), frame)


def load(tmp_path, records, max_records=None):
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return replay.load_recording(path, [17, 24], max_records)


def run_loaded(data, mode="assumed_tow3_command_review", age=1.):
    output = io.StringIO()
    summary = replay.replay(data, [17, 24], shadow.ExploratoryBand(10, 20), age, mode, output)
    return summary, [json.loads(line) for line in output.getvalue().splitlines()]


def test_strict_causal_join_equal_timestamps_and_cross_stream_file_order(tmp_path):
    # A state written after commands in the file may still have an earlier host
    # reception. Equal-time and between-command states must not assess the step.
    data = load(tmp_path, [command(100), state(90), state(100, 1), command(200, 1.1),
                           state(150, 1), state(200, 1)])
    summary, rows = run_loaded(data)
    assert rows[1]["selected_state_receive_ns"] == 90
    assert rows[1]["latest_state_before_current_ns"] == 150
    assert rows[1]["state_to_previous_command_s"] == 10 / 1e9
    assert rows[1]["state_to_current_command_s"] == 110 / 1e9
    assert rows[1]["decisions"][0]["scale"] == 0
    assert summary["timing_counts"] == {"no_previous_recorded_command": 1, "causal_fresh_interval": 1,
                                         "no_state_before_previous_command": 0, "stale_state": 0}
    assert summary["counts"]["selected_axis_decisions"] == 4


@pytest.mark.parametrize("stream,stamps", [("lowstate", [100, 90]), ("lowstate", [100, 100]),
                                           ("lowcmd_in", [100, 90]), ("lowcmd_in", [100, 100])])
def test_nonincreasing_relevant_stream_timestamps_abort(tmp_path, stream, stamps):
    builder = state if stream == "lowstate" else command
    with pytest.raises(replay.ReplayInputError, match="nonincreasing"):
        load(tmp_path, [builder(t) for t in stamps])


def test_intervals_use_recorded_reference_not_shadow_accumulation(tmp_path):
    data = load(tmp_path, [state(1), command(10, 1), command(20, 1.1), command(30, 1.2)])
    original = deepcopy(data)
    summary, rows = run_loaded(data)
    assert rows[1]["decisions"][0]["proposed_reference"] == 1
    assert rows[2]["decisions"][0]["q_previous_recorded"] == 1.1
    assert rows[2]["decisions"][0]["proposed_reference"] == 1.1
    assert data == original
    assert summary["counts"]["attenuated"] == 4


def test_unmatched_stale_and_status_invalid_are_counted(tmp_path):
    data = load(tmp_path, [command(100), state(150), command(200, 1.1),
                           state(250, status=8), command(300, 1.2), command(400, 1.3)])
    summary, rows = run_loaded(data, age=60 / 1e9)
    assert summary["timing_counts"]["no_state_before_previous_command"] == 1
    assert summary["timing_counts"]["stale_state"] == 2
    assert summary["reason_counts"]["stale_state"] == 2
    assert summary["reason_counts"]["state_status_invalid_or_unknown"] == 2
    assert summary["counts"]["unknown"] == summary["counts"]["selected_axis_decisions"]
    assert all(d["scale"] in (None, 1) for row in rows for d in row["decisions"])


def test_ownership_and_gain_changes_are_excluded(tmp_path):
    data = load(tmp_path, [state(1), command(10), command(20, 1.1, frame="another"),
                           command(30, 1.2, frame="another", kp=90)])
    summary, _ = run_loaded(data)
    assert summary["reason_counts"]["command_source_changed"] == 2
    assert summary["reason_counts"]["other_command_fields_changed"] == 2


def test_mode_unknown_and_non_tow_replay_do_not_attenuate(tmp_path):
    data = load(tmp_path, [state(1), command(10), command(20, 1.1)])
    for mode, reason in [("unknown", "mode_unknown"), ("non_tow3", "non_tow_mode_not_assessed")]:
        summary, rows = run_loaded(data, mode)
        assert summary["counts"]["attenuated"] == 0
        assert rows[1]["decisions"][0]["reason"] == reason


def test_coupled_observations_are_separate_and_input_hash_is_traceable(tmp_path):
    data = load(tmp_path, [state(1), command(10), command(20)])
    summary, rows = run_loaded(data)
    assert data["provenance"]["input_sha256"] == hashlib.sha256((tmp_path / "input.jsonl").read_bytes()).hexdigest()
    assert data["provenance"]["hash_scope"] == "entire_file"
    assert summary["coupled_indices_unassessed"] == [20, 21, 27, 28]
    assert len(rows[1]["coupled_wrist_load_observations"]) == 4
    assert summary["observed_loads"]["20"]["motor"]["finite_samples"] == 1


def test_bounded_extraction_labels_prefix_hash(tmp_path):
    data = load(tmp_path, [state(1), command(10), command(20)], max_records=2)
    assert data["provenance"]["bounded_prefix"]
    assert data["provenance"]["hash_scope"] == "consumed_prefix"
    assert data["provenance"]["records_read"] == 2


@pytest.mark.parametrize("problem", ["schema", "write_time", "duplicate_index"])
def test_unknown_schema_and_inconsistent_timing_abort(tmp_path, problem):
    value = state(100)
    if problem == "schema":
        value["schema_version"] = 2
    elif problem == "write_time":
        value["host_write_monotonic_ns"] = 90
    else:
        value["data"]["joint_states"].append(value["data"]["joint_states"][0])
    with pytest.raises(replay.ReplayInputError):
        load(tmp_path, [value])


def test_cli_output_is_exclusive_and_no_core_runtime_is_imported(tmp_path):
    load(tmp_path, [state(1), command(10), command(20, 1.1)])
    args = [str(tmp_path / "input.jsonl"), "--output-dir", str(tmp_path / "out"),
            "--indices", "17", "24", "--exploratory-onset-nm", "10",
            "--exploratory-full-nm", "20", "--max-state-age-ms", "100",
            "--mode-review", "assumed_tow3_command_review"]
    # -S proves the CLI/module do not need installed site-packages at all.
    proc = subprocess.run([sys.executable, "-P", "-B", "-S", str(SCRIPT), *args],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["counts"]["attenuated"] == 2
    assert Path(summary["implementation"]["module"]).resolve() == replay.MODULE_PATH
    assert json.loads((tmp_path / "out/summary.json").read_text()) == summary
    second = subprocess.run([sys.executable, "-P", "-B", "-S", str(SCRIPT), *args],
                            capture_output=True, text=True)
    assert second.returncode == 2 and "cannot create new output directory" in second.stderr


def test_cli_schema_failure_has_aborted_summary_and_no_decisions(tmp_path, capsys):
    source = tmp_path / "bad.jsonl"
    source.write_text('{"schema":"unknown"}\n')
    result = replay.main([str(source), "--output-dir", str(tmp_path / "aborted"),
                          "--indices", "17", "--exploratory-onset-nm", "10",
                          "--exploratory-full-nm", "20", "--max-state-age-ms", "100"])
    assert result == 2
    assert json.loads(capsys.readouterr().out)["status"] == "aborted"
    assert not (tmp_path / "aborted/decisions.jsonl").exists()


@pytest.mark.parametrize("value", [None, [], {"units": []}])
def test_malformed_metadata_aborts_with_schema_error(tmp_path, value):
    record = dict(schema="igris-observation-jsonl", schema_version=1,
                  record_type="metadata", metadata=value)
    with pytest.raises(replay.ReplayInputError, match="structure"):
        load(tmp_path, [record])


def test_empty_input_aborts(tmp_path):
    with pytest.raises(replay.ReplayInputError, match="empty input"):
        load(tmp_path, [])


def health_record(**changes):
    health = dict(enqueued=3, written=3, dropped_queue_full=0, capture_errors=0,
                  serialization_errors=0, write_errors=0, flush_errors=0,
                  enabled=True, closed=True, queue_capacity=4096, queue_depth=0,
                  last_error=None)
    health.update(changes)
    return dict(schema="igris-observation-jsonl", schema_version=1,
                record_type="health", closed_wall_time_ns=1000,
                host_write_monotonic_ns=100, health=health)


@pytest.mark.parametrize("counters", [{}, dict(written=17, dropped_queue_full=2,
                                             capture_errors=3, serialization_errors=4,
                                             write_errors=5, flush_errors=6,
                                             last_error="recorded write failure")])
def test_health_trailer_is_preserved_in_cli_summary(tmp_path, capsys, counters):
    trailer = health_record(**counters)
    original = deepcopy(trailer)
    load(tmp_path, [state(1), command(10), command(20, 1.1), trailer])
    result = replay.main([str(tmp_path / "input.jsonl"), "--output-dir", str(tmp_path / "out"),
                          "--indices", "17", "24", "--exploratory-onset-nm", "10",
                          "--exploratory-full-nm", "20", "--max-state-age-ms", "100",
                          "--mode-review", "assumed_tow3_command_review"])
    summary = json.loads(capsys.readouterr().out)
    assert result == 0 and summary["status"] == "complete"
    assert summary["recorder_health_records"] == [dict(line=4, record=original)]
    assert summary["provenance"]["stream_counts"]["health"] == 1
    assert summary["provenance"]["records_read"] == 4
    assert summary["provenance"]["hash_scope"] == "entire_file"
    assert summary["provenance"]["input_sha256"] == hashlib.sha256((tmp_path / "input.jsonl").read_bytes()).hexdigest()
    assert summary["command_count"] == 2 and summary["counts"]["selected_axis_decisions"] == 4
    assert json.loads((tmp_path / "out/summary.json").read_text()) == summary
    assert len((tmp_path / "out/decisions.jsonl").read_text().splitlines()) == 2
    assert "recorder-observer reception order only" in summary["timing_policy"]
    assert any("causality to producer publication or hardware application is not proven" in s
               for s in summary["limitations"])
    assert trailer == original


def test_multiple_health_records_retained_without_summing_and_prefix_absence(tmp_path):
    early = health_record(closed=False, written=1, dropped_queue_full=2)
    final = health_record(written=4, dropped_queue_full=5)
    records = [state(1), early, command(10), command(20), final]
    data = load(tmp_path, records)
    summary, _ = run_loaded(data)
    assert summary["recorder_health_records"] == [dict(line=2, record=early), dict(line=5, record=final)]
    assert data["provenance"]["stream_counts"]["health"] == 2
    prefix = load(tmp_path, records, max_records=1)
    assert prefix["recorder_health_records"] == []


@pytest.mark.parametrize("change,match", [({"schema": "unknown"}, "unknown input schema"),
                                        ({"schema_version": 2}, "unknown input schema"),
                                        ({"health": None}, "unknown health structure"),
                                        ({"health": []}, "unknown health structure"),
                                        ({"record_type": "unknown"}, "unknown record structure")])
def test_health_support_does_not_accept_unknown_schema_or_malformed_records(tmp_path, change, match):
    record = health_record()
    record.update(change)
    with pytest.raises(replay.ReplayInputError, match=match):
        load(tmp_path, [record])
