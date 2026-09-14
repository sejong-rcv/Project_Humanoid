import json

import pytest

from robot_agent_monitor.approach_scenarios import make_approach_scenario_source
from robot_agent_monitor.approach_sources import (
    ApproachJsonlTraceSource,
    materialize_approach_trace,
    write_approach_jsonl,
)
from robot_agent_monitor.contracts import TraceLoadError, TransportKind


def test_jsonl_round_trip_preserves_samples_and_changes_only_transport(
    tmp_path,
) -> None:
    original = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    path = tmp_path / "approach.jsonl"
    write_approach_jsonl(original, path)
    replayed = materialize_approach_trace(ApproachJsonlTraceSource(path))
    assert replayed.samples == original.samples
    assert replayed.metadata.data_origin == "SYNTHETIC"
    assert replayed.metadata.transport_kind is TransportKind.JSONL_REPLAY


def test_jsonl_reports_malformed_line_number(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"schema_version":\n', encoding="utf-8")
    with pytest.raises(TraceLoadError, match="line 1"):
        ApproachJsonlTraceSource(path)


def test_jsonl_rejects_empty_input(tmp_path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(TraceLoadError, match="at least one"):
        ApproachJsonlTraceSource(path)


@pytest.mark.parametrize("field", ["seq", "t_s"])
def test_jsonl_rejects_non_increasing_order(tmp_path, field: str) -> None:
    run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    first = run.samples[0].to_dict()
    second = run.samples[1].to_dict()
    second[field] = first[field]
    if field == "t_s":
        for observation_name in ("left", "right", "torso"):
            observation = second[observation_name]
            assert isinstance(observation, dict)
            observation["capture_t_s"] = first[field]
    path = tmp_path / "order.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in (first, second)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceLoadError, match="strictly increasing"):
        ApproachJsonlTraceSource(path)


def test_jsonl_rejects_changed_run_identity(tmp_path) -> None:
    run = materialize_approach_trace(
        make_approach_scenario_source("approach_success")
    )
    first = run.samples[0].to_dict()
    second = run.samples[1].to_dict()
    second["run_id"] = "other"
    path = tmp_path / "identity.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in (first, second)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceLoadError, match="remain constant"):
        ApproachJsonlTraceSource(path)
