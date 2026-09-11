import json

import pytest

from robot_agent_monitor.__main__ import main
from robot_agent_monitor.contracts import TraceLoadError, TransportKind
from robot_agent_monitor.scenarios import make_scenario_source
from robot_agent_monitor.sources import (
    JsonlTraceSource,
    materialize_trace,
    write_trace_jsonl,
)


def test_jsonl_round_trip_preserves_origin_and_changes_transport(tmp_path) -> None:
    original = materialize_trace(make_scenario_source("success"))
    path = tmp_path / "success.jsonl"
    write_trace_jsonl(original, path)
    replayed = materialize_trace(JsonlTraceSource(path))
    assert replayed.samples == original.samples
    assert replayed.metadata.data_origin == "SYNTHETIC"
    assert replayed.metadata.transport_kind is TransportKind.JSONL_REPLAY


@pytest.mark.parametrize("field", ["seq", "t_s"])
def test_jsonl_rejects_non_increasing_order(tmp_path, field: str) -> None:
    run = materialize_trace(make_scenario_source("success"))
    first = run.samples[0].to_dict()
    second = run.samples[1].to_dict()
    second[field] = first[field]
    path = tmp_path / "bad.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in (first, second)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceLoadError, match="strictly increasing"):
        materialize_trace(JsonlTraceSource(path))


def test_malformed_jsonl_reports_line_number(tmp_path) -> None:
    path = tmp_path / "malformed.jsonl"
    path.write_text('{"schema_version":\n', encoding="utf-8")
    with pytest.raises(TraceLoadError, match="line 1"):
        JsonlTraceSource(path)


def test_invalid_utf8_is_a_trace_error_and_cli_exit_two(tmp_path, capsys) -> None:
    path = tmp_path / "invalid-utf8.jsonl"
    path.write_bytes(b"\xff\xfe\n")
    with pytest.raises(TraceLoadError, match="UTF-8"):
        JsonlTraceSource(path)
    assert main(["--jsonl", str(path)]) == 2
    assert "Trace load error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("seq", 0, "seq must be strictly increasing"),
        ("t_s", 0.0, "t_s must be strictly increasing"),
        (
            "source_id",
            "changed",
            "run_id, data_origin, and source_id must remain constant",
        ),
    ],
)
def test_jsonl_run_violation_reports_physical_line_with_blanks(
    tmp_path, field: str, value: object, reason: str
) -> None:
    run = materialize_trace(make_scenario_source("success"))
    first = run.samples[0].to_dict()
    second = run.samples[1].to_dict()
    second[field] = value
    path = tmp_path / "bad-run.jsonl"
    path.write_text(
        json.dumps(first) + "\n\n" + json.dumps(second) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(TraceLoadError, match=rf"line 3: {reason}"):
        JsonlTraceSource(path)
