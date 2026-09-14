"""Validated sources and JSONL transport for approach traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Protocol

from .approach_contracts import (
    ApproachRun,
    ApproachRunMetadata,
    ApproachSample,
    CameraId,
    parse_approach_sample,
)
from .contracts import TraceLoadError, TransportKind


class ApproachTraceSource(Protocol):
    @property
    def metadata(self) -> ApproachRunMetadata:
        raise NotImplementedError

    def __iter__(self) -> Iterator[ApproachSample]:
        raise NotImplementedError


def _validate_sample_side(sample: ApproachSample, line_number: int | None = None) -> None:
    if sample.left is not None and sample.left.camera_id is not CameraId.LEFT_WRIST:
        raise TraceLoadError("left camera identity changed", line_number)
    if sample.right is not None and sample.right.camera_id is not CameraId.RIGHT_WRIST:
        raise TraceLoadError("right camera identity changed", line_number)


def materialize_approach_trace(source: ApproachTraceSource) -> ApproachRun:
    samples = tuple(source)
    if not samples:
        raise TraceLoadError("approach trace must contain at least one sample")

    first = samples[0]
    metadata = source.metadata
    identity = (first.run_id, first.data_origin, first.source_id)
    if (metadata.run_id, metadata.data_origin, metadata.source_id) != identity:
        raise TraceLoadError("source metadata does not match its samples")
    _validate_sample_side(first)

    previous = first
    for sample in samples[1:]:
        _validate_sample_side(sample)
        if (sample.run_id, sample.data_origin, sample.source_id) != identity:
            raise TraceLoadError(
                "run_id, data_origin, and source_id must remain constant"
            )
        if sample.seq <= previous.seq:
            raise TraceLoadError("seq must be strictly increasing")
        if sample.t_s <= previous.t_s:
            raise TraceLoadError("t_s must be strictly increasing")
        previous = sample
    return ApproachRun(metadata=metadata, samples=samples)


def write_approach_jsonl(run: ApproachRun, path: Path) -> None:
    rows = (
        json.dumps(sample.to_dict(), ensure_ascii=False, separators=(",", ":"))
        for sample in run.samples
    )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class ApproachJsonlTraceSource:
    def __init__(self, path: Path) -> None:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeError as error:
            raise TraceLoadError(f"JSONL must be valid UTF-8: {error}") from error
        except OSError as error:
            raise TraceLoadError(f"cannot read JSONL: {error}") from error

        samples: list[ApproachSample] = []
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise TraceLoadError(
                    f"invalid JSON: {error.msg}", line_number
                ) from error
            sample = parse_approach_sample(payload, line_number=line_number)
            _validate_sample_side(sample, line_number)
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
            raise TraceLoadError("approach JSONL trace must contain at least one sample")
        self._samples = tuple(samples)
        first = self._samples[0]
        self._metadata = ApproachRunMetadata(
            run_id=first.run_id,
            data_origin=first.data_origin,
            source_id=first.source_id,
            transport_kind=TransportKind.JSONL_REPLAY,
        )

    @property
    def metadata(self) -> ApproachRunMetadata:
        return self._metadata

    def __iter__(self) -> Iterator[ApproachSample]:
        return iter(self._samples)
