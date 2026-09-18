"""Streaming, offline quality checks for IGRIS observation JSONL files.

This report intentionally stops at recording integrity.  It does not align
clocks, estimate actuator delay/deadband, or make a model recommendation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
from typing import Any

from .recording import SCHEMA_NAME, SCHEMA_VERSION


_EXPECTED = {
    "lowstate": {
        "motor_states": ("q", "dq", "tau_est", "temperature", "status_bits"),
        "joint_states": ("q", "dq"),
    },
    "lowcmd_in": {"command": ("q", "dq", "tau", "kp", "kd", "kinematic_modes")},
    "lowcmd_out": {"command": ("q", "dq", "tau", "kp", "kd", "kinematic_modes")},
}


def _percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index] / 1_000_000


def _interval_report(values: list[int], nonpositive: int) -> dict[str, Any]:
    positive = [value for value in values if value > 0]
    return {
        "interval_count": len(values),
        "nonpositive_intervals": nonpositive,
        "min_ms": None if not positive else min(positive) / 1_000_000,
        "mean_ms": (
            None if not positive else statistics.fmean(positive) / 1_000_000
        ),
        "median_ms": (
            None if not positive else statistics.median(positive) / 1_000_000
        ),
        "p95_ms": _percentile(positive, 0.95),
        "max_ms": None if not positive else max(positive) / 1_000_000,
    }


def _note_field(
    result: dict[str, dict[str, int]], path: str, values: list[Any]
) -> None:
    entry = result.setdefault(path, {"observed": 0, "missing_or_null": 0})
    entry["observed"] += len(values)
    entry["missing_or_null"] += sum(value is None for value in values)


def _field_quality(record: dict, result: dict[str, dict[str, int]]) -> None:
    stream = record.get("stream")
    expected = _EXPECTED.get(stream)
    if expected is None:
        return
    data = record.get("data")
    if not isinstance(data, dict):
        for group, fields in expected.items():
            for field in fields:
                _note_field(result, f"{stream}.{group}.{field}", [None])
        return
    for group, fields in expected.items():
        value = data.get(group)
        if group == "command":
            command = value if isinstance(value, dict) else {}
            for field in fields:
                field_value = command.get(field)
                values = (
                    field_value
                    if isinstance(field_value, list) and field_value
                    else [None if isinstance(field_value, list) else field_value]
                )
                _note_field(result, f"{stream}.{group}.{field}", values)
        else:
            items = value if isinstance(value, list) else []
            if not items:
                for field in fields:
                    _note_field(result, f"{stream}.{group}.{field}", [None])
                continue
            for field in fields:
                values = [
                    item.get(field) if isinstance(item, dict) else None
                    for item in items
                ]
                _note_field(result, f"{stream}.{group}.{field}", values)


def summarize_recording(path: str | Path) -> dict[str, Any]:
    """Read one JSONL file without modifying it and return quality evidence."""

    path = Path(path)
    record_types: Counter[str] = Counter()
    streams: Counter[str] = Counter()
    invalid_schema = 0
    malformed_lines = 0
    blank_lines = 0
    total_lines = 0
    missing_fields: dict[str, dict[str, int]] = {}
    last_host: dict[str, int] = {}
    intervals: dict[str, list[int]] = {}
    nonpositive: Counter[str] = Counter()
    missing_host: Counter[str] = Counter()
    sequence: dict[str, dict[str, Any]] = {}
    header_quality: dict[str, Counter[str]] = {}
    command_shape_issues: Counter[str] = Counter()
    publish_outcomes: Counter[str] = Counter()
    health_records: list[dict] = []

    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            total_lines += 1
            if not line.strip():
                blank_lines += 1
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                malformed_lines += 1
                continue
            if not isinstance(record, dict):
                malformed_lines += 1
                continue
            if (
                record.get("schema") != SCHEMA_NAME
                or record.get("schema_version") != SCHEMA_VERSION
            ):
                invalid_schema += 1
            record_type = str(record.get("record_type", "missing"))
            record_types[record_type] += 1
            if record_type == "health":
                health = record.get("health")
                if isinstance(health, dict):
                    health_records.append(health)
                continue
            if record_type != "sample":
                continue

            stream = str(record.get("stream", "missing"))
            streams[stream] += 1
            _field_quality(record, missing_fields)
            header_stats = header_quality.setdefault(stream, Counter())

            if stream == "lowcmd_out":
                outcome = record.get("outcome")
                if not isinstance(outcome, dict):
                    publish_outcomes["missing"] += 1
                elif outcome.get("success") is True:
                    publish_outcomes["success"] += 1
                elif outcome.get("success") is False:
                    publish_outcomes["failed"] += 1
                    if outcome.get("write_called") is not True:
                        publish_outcomes["failed_before_write"] += 1
                else:
                    publish_outcomes["unknown"] += 1

            if stream in ("lowcmd_in", "lowcmd_out"):
                data = record.get("data")
                command = data.get("command") if isinstance(data, dict) else None
                command = command if isinstance(command, dict) else {}
                for field in ("q", "dq", "tau", "kp", "kd"):
                    value = command.get(field)
                    if not isinstance(value, list) or len(value) != 31:
                        command_shape_issues[f"{stream}.command.{field}"] += 1
                modes = command.get("kinematic_modes")
                if not isinstance(modes, list) or len(modes) != 5:
                    command_shape_issues[
                        f"{stream}.command.kinematic_modes"
                    ] += 1

            host = (
                record.get("host_publish_attempt_monotonic_ns")
                if stream == "lowcmd_out"
                else record.get("host_receive_monotonic_ns")
            )
            if type(host) is int:
                if stream in last_host:
                    delta = host - last_host[stream]
                    intervals.setdefault(stream, []).append(delta)
                    if delta <= 0:
                        nonpositive[stream] += 1
                last_host[stream] = host
            else:
                missing_host[stream] += 1

            stats = sequence.setdefault(
                stream,
                {
                    "samples_with_sequence": 0,
                    "missing_sequence": 0,
                    "observed_forward_gaps": 0,
                    "observed_sequence_positions_skipped": 0,
                    "duplicates": 0,
                    "wraps": 0,
                    "reset_or_reordering": 0,
                    "frame_id_changes": 0,
                    "_previous": None,
                    "_frame": None,
                    "_frame_seen": False,
                },
            )
            header = record.get("source_header")
            header = header if isinstance(header, dict) else {}
            if not header:
                header_stats["missing_header"] += 1
            if not isinstance(header.get("timestamp"), dict):
                header_stats["missing_source_timestamp"] += 1
            if header.get("frame_id") is None:
                header_stats["missing_frame_id"] += 1
            seq = header.get("sequence")
            frame = header.get("frame_id")
            if type(seq) is not int or not 0 <= seq < 2**32:
                stats["missing_sequence"] += 1
                continue
            stats["samples_with_sequence"] += 1
            if stats["_frame_seen"] and frame != stats["_frame"]:
                stats["frame_id_changes"] += 1
                stats["_previous"] = None
            stats["_frame"], stats["_frame_seen"] = frame, True
            previous = stats["_previous"]
            if previous is not None:
                if seq == previous:
                    stats["duplicates"] += 1
                elif seq > previous:
                    gap = seq - previous - 1
                    if gap:
                        stats["observed_forward_gaps"] += 1
                        stats["observed_sequence_positions_skipped"] += gap
                elif previous >= 3 * (2**32) // 4 and seq < (2**32) // 4:
                    stats["wraps"] += 1
                    gap = (2**32 - previous) + seq - 1
                    if gap:
                        stats["observed_forward_gaps"] += 1
                        stats["observed_sequence_positions_skipped"] += gap
                else:
                    # A source restart and packet reordering cannot be
                    # distinguished from this recording alone.  Start a new
                    # segment so the next forward value is not a fake huge gap.
                    stats["reset_or_reordering"] += 1
            stats["_previous"] = seq

    for stats in sequence.values():
        for private in ("_previous", "_frame", "_frame_seen"):
            stats.pop(private, None)

    interval_report = {
        stream: _interval_report(values, nonpositive[stream])
        for stream, values in intervals.items()
    }
    for stream in streams:
        interval_report.setdefault(stream, _interval_report([], 0))
        interval_report[stream]["samples_without_host_timestamp"] = missing_host[stream]

    final_health = health_records[-1] if health_records else None
    reported_loss = None
    if final_health is not None:
        reported_loss = {
            name: final_health.get(name)
            for name in (
                "dropped_queue_full",
                "capture_errors",
                "serialization_errors",
                "write_errors",
                "flush_errors",
            )
        }
    return {
        "schema": SCHEMA_NAME,
        "supported_schema_version": SCHEMA_VERSION,
        "path": str(path),
        "total_lines": total_lines,
        "blank_lines": blank_lines,
        "malformed_lines": malformed_lines,
        "invalid_schema_records": invalid_schema,
        "record_counts": {
            "by_type": dict(sorted(record_types.items())),
            "by_stream": dict(sorted(streams.items())),
        },
        "host_interarrival": interval_report,
        "sequence": sequence,
        "source_header_missing": {
            stream: dict(sorted(counts.items()))
            for stream, counts in sorted(header_quality.items())
        },
        "missing_fields": dict(sorted(missing_fields.items())),
        "command_shape_issues": dict(sorted(command_shape_issues.items())),
        "publish_outcomes": dict(sorted(publish_outcomes.items())),
        "loss": {
            "end_health_present": bool(health_records),
            "health_record_count": len(health_records),
            "reported": reported_loss,
        },
        "limits": [
            "Host interarrival uses only host CLOCK_MONOTONIC timestamps within each stream.",
            "Source timestamps are not subtracted from host timestamps or aligned across clocks.",
            "Backward sequence movement is ambiguous and reported as reset_or_reordering.",
            "Observed forward sequence gaps are discontinuities, not proof of packet loss.",
            "Publisher success means only the local SDK write return, not controller receipt or application.",
            "No physical delay, deadband, slack, or model recommendation is estimated.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report recording integrity without estimating physical delay."
    )
    parser.add_argument("recording", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(summarize_recording(args.recording), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
