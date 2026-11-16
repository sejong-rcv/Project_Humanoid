"""Finite, observation-only hardware capture command."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from .quality import summarize_recording
from ..core.robot import Robot


_RECORDER_FAILURES = (
    "dropped_queue_full",
    "capture_errors",
    "serialization_errors",
    "write_errors",
    "flush_errors",
)


def _positive_duration(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("duration must be a number") from exc
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("duration must be positive and finite")
    return result


def _positive_integer(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("queue size must be an integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("queue size must be positive")
    return result


def capture_quality_status(
    report: dict,
    capture_health: dict,
    *,
    capture_error: BaseException | None = None,
) -> dict:
    """Apply the small capture-acceptance gate without judging telemetry nulls."""

    issues = []
    loss = report.get("loss") if isinstance(report, dict) else None
    loss = loss if isinstance(loss, dict) else {}
    if loss.get("end_health_present") is not True:
        issues.append({"code": "missing_end_health"})

    malformed = report.get("malformed_lines", 0)
    if type(malformed) is int and malformed > 0:
        issues.append({"code": "malformed_jsonl", "count": malformed})
    invalid_schema = report.get("invalid_schema_records", 0)
    if type(invalid_schema) is int and invalid_schema > 0:
        issues.append({"code": "invalid_schema", "count": invalid_schema})

    counts = report.get("record_counts")
    counts = counts if isinstance(counts, dict) else {}
    streams = counts.get("by_stream")
    streams = streams if isinstance(streams, dict) else {}
    if streams.get("lowstate", 0) == 0:
        issues.append({"code": "zero_lowstate"})

    reported = loss.get("reported")
    reported = reported if isinstance(reported, dict) else {}
    capture_health = capture_health if isinstance(capture_health, dict) else {}
    if capture_health.get("health_error"):
        issues.append(
            {
                "code": "recorder_health_error",
                "error": str(capture_health["health_error"]),
            }
        )
    for name in _RECORDER_FAILURES:
        values = [
            value
            for value in (reported.get(name), capture_health.get(name))
            if type(value) is int
        ]
        count = max(values, default=0)
        if count > 0:
            issues.append({"code": f"recorder_{name}", "count": count})

    if capture_error is not None:
        issues.append(
            {
                "code": "capture_exception",
                "error_type": type(capture_error).__name__,
                "error": str(capture_error),
            }
        )
    return {
        "ok": not issues,
        "status": "pass" if not issues else "fail",
        "issues": issues,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Record finite IGRIS SDK observations only. This command never "
            "prepares motion, creates a LowCmd publisher, or invokes services."
        )
    )
    parser.add_argument("output", type=Path, help="new JSONL path (must not exist)")
    parser.add_argument("--duration", required=True, type=_positive_duration)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--queue-size", type=_positive_integer, default=4096)
    args = parser.parse_args(argv)

    if args.output.exists():
        parser.error(f"refusing to overwrite existing recording: {args.output}")

    robot = None
    capture_error = None
    capture_traceback = None
    try:
        robot = Robot(
            config=args.config,
            record_path=args.output,
            record_queue_size=args.queue_size,
            record_metadata={
                "capture_kind": "sdk_observation",
                "requested_duration_s": args.duration,
                "read_only": True,
            },
        )
        # Context entry subscribes to SDK observations.  No status poll,
        # prepare, motion, acquire, service, torque, or mode method is called.
        with robot:
            deadline = time.monotonic() + args.duration
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, 0.1))
    except BaseException as exc:
        capture_error = exc
        capture_traceback = exc.__traceback__

    capture_health = {"enabled": False}
    if robot is not None:
        try:
            capture_health = robot.recording_health()
        except Exception as exc:
            capture_health = {
                "enabled": True,
                "health_error": f"{type(exc).__name__}: {exc}",
            }

    summary_error = None
    report = None
    if args.output.exists():
        try:
            report = summarize_recording(args.output)
        except Exception as exc:
            summary_error = exc
    if report is None:
        report = {
            "path": str(args.output),
            "quality_status": {
                "ok": False,
                "status": "fail",
                "issues": [
                    {
                        "code": "summary_error" if summary_error else "missing_recording",
                        "error": None if summary_error is None else str(summary_error),
                    }
                ],
            },
        }
    else:
        report["capture_health"] = capture_health
        report["quality_status"] = capture_quality_status(
            report, capture_health, capture_error=capture_error
        )

    try:
        print(json.dumps(report, indent=2, sort_keys=True))
    except Exception:
        if capture_error is None:
            raise
    if capture_error is not None:
        raise capture_error.with_traceback(capture_traceback)
    return 0 if report["quality_status"]["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
