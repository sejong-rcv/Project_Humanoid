"""Reusable trace sources and JSONL transport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Protocol

from .contracts import (
    TraceLoadError,
    TraceRun,
    TraceRunMetadata,
    TraceSample,
    TransportKind,
    parse_trace_sample,
)


class TraceSource(Protocol):
    @property
    def metadata(self) -> TraceRunMetadata:
        raise NotImplementedError

    def __iter__(self) -> Iterator[TraceSample]:
        raise NotImplementedError


def materialize_trace(source: TraceSource) -> TraceRun:
    """Read a source and enforce its run-level invariants."""

    samples = tuple(source)
    if not samples:
        raise TraceLoadError("trace must contain at least one sample")

    first = samples[0]
    metadata = source.metadata
    expected_identity = (first.run_id, first.data_origin, first.source_id)
    metadata_identity = (metadata.run_id, metadata.data_origin, metadata.source_id)
    if metadata_identity != expected_identity:
        raise TraceLoadError("source metadata does not match its samples")

    previous = first
    for sample in samples[1:]:
        if (sample.run_id, sample.data_origin, sample.source_id) != expected_identity:
            raise TraceLoadError(
                "run_id, data_origin, and source_id must remain constant"
            )
        if sample.seq <= previous.seq:
            raise TraceLoadError("seq must be strictly increasing")
        if sample.t_s <= previous.t_s:
            raise TraceLoadError("t_s must be strictly increasing")
        previous = sample

    return TraceRun(metadata=metadata, samples=samples)


def write_trace_jsonl(run: TraceRun, path: Path) -> None:
    """Write a validated run as compact UTF-8 JSON Lines."""

    rows = (
        json.dumps(sample.to_dict(), ensure_ascii=False, separators=(",", ":"))
        for sample in run.samples
    )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class JsonlTraceSource:
    """An immutable, repeatedly iterable JSONL replay source."""

    def __init__(self, path: Path) -> None:
        samples: list[TraceSample] = []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeError as error:
            raise TraceLoadError(f"JSONL must be valid UTF-8: {error}") from error
        except OSError as error:
            raise TraceLoadError(f"cannot read JSONL: {error}") from error

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise TraceLoadError(f"invalid JSON: {error.msg}", line_number) from error
            sample = parse_trace_sample(payload, line_number=line_number)
            if samples:
                first = samples[0]
                previous = samples[-1]
                if (
                    sample.run_id,
                    sample.data_origin,
                    sample.source_id,
                ) != (first.run_id, first.data_origin, first.source_id):
                    raise TraceLoadError(
                        "run_id, data_origin, and source_id must remain constant",
                        line_number,
                    )
                if sample.seq <= previous.seq:
                    raise TraceLoadError(
                        "seq must be strictly increasing", line_number
                    )
                if sample.t_s <= previous.t_s:
                    raise TraceLoadError(
                        "t_s must be strictly increasing", line_number
                    )
            samples.append(sample)

        if not samples:
            raise TraceLoadError("JSONL trace must contain at least one sample")

        self._samples = tuple(samples)
        first = self._samples[0]
        self._metadata = TraceRunMetadata(
            run_id=first.run_id,
            data_origin=first.data_origin,
            source_id=first.source_id,
            transport_kind=TransportKind.JSONL_REPLAY,
        )

    @property
    def metadata(self) -> TraceRunMetadata:
        return self._metadata

    def __iter__(self) -> Iterator[TraceSample]:
        return iter(self._samples)
