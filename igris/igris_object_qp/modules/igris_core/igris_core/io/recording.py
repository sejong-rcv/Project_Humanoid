"""Small, callback-safe JSONL observation recorder.

The producer side only builds plain Python values and performs a non-blocking
bounded-queue insertion.  JSON encoding and file I/O belong to one background
thread.  This module deliberately does not correlate source timestamps with
the host monotonic clock.
"""

from __future__ import annotations

import copy
import json
import queue
from collections.abc import Mapping
from pathlib import Path
import threading
import time
from typing import Any


SCHEMA_NAME = "igris-observation-jsonl"
SCHEMA_VERSION = 1
_STOP = object()


def recording_identity_metadata(
    validated_config: Mapping[str, Any],
    *,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Return plain execution identity from an already validated config.

    Config validation and profile/backend consistency remain the responsibility
    of :func:`igris_core.core.config.load_config`.  This helper only selects the
    stable identity fields that belong in a recording metadata record.
    """

    if not isinstance(validated_config, Mapping):
        raise TypeError("validated_config must be a mapping")
    execution = validated_config.get("execution", {})
    simulator = validated_config.get("simulator", {})
    if not isinstance(execution, Mapping) or not isinstance(simulator, Mapping):
        raise TypeError("validated_config must contain mapping tables")

    identity = {
        key: value
        for key, value in (
            ("profile", execution.get("profile")),
            ("backend", execution.get("backend")),
            ("simulator_version", simulator.get("simulator_version")),
            ("fixed_timestep_s", simulator.get("fixed_timestep_s")),
            ("seed", simulator.get("seed")),
            ("manifest_sha256", manifest_sha256),
        )
        if value is not None
    }
    try:
        # Validate without converting values such as enums or Paths to strings:
        # recording identity must remain ordinary JSON data.
        json.dumps(identity, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("recording identity values must be plain JSON-safe values") from exc
    return copy.deepcopy(identity)


class JsonlRecorder:
    """Write observation records without blocking transport callbacks."""

    def __init__(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
        queue_size: int = 4096,
    ) -> None:
        if type(queue_size) is not int or queue_size <= 0:
            raise ValueError("record_queue_size must be a positive integer")
        self.path = Path(path)
        # Exclusive creation is intentional: a capture must never overwrite an
        # earlier hardware recording, including in a check-then-open race.
        self._file = self.path.open("x", encoding="utf-8")
        self._queue: queue.Queue[object] = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._closed = False
        self._counters = {
            "enqueued": 0,
            "written": 0,
            "dropped_queue_full": 0,
            "capture_errors": 0,
            "serialization_errors": 0,
            "write_errors": 0,
            "flush_errors": 0,
        }
        self._last_error: str | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="igris-jsonl-recorder",
            daemon=True,
        )
        self._thread.start()
        self.record(
            {
                "record_type": "metadata",
                "created_wall_time_ns": time.time_ns(),
                "metadata": copy.deepcopy(metadata or {}),
            }
        )

    def _increment(self, name: str) -> None:
        with self._lock:
            self._counters[name] += 1

    def _set_error(self, exc: BaseException) -> None:
        with self._lock:
            self._last_error = f"{type(exc).__name__}: {exc}"

    def record(self, record: dict[str, Any]) -> bool:
        """Queue a plain record, returning false when it was observably lost."""

        envelope = {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            **record,
        }
        # Closing and insertion are serialized so a producer cannot enqueue
        # behind the shutdown sentinel.
        with self._lock:
            if self._closed:
                self._counters["capture_errors"] += 1
                self._last_error = "record attempted after recorder close"
                return False
            try:
                self._queue.put_nowait(envelope)
            except queue.Full:
                self._counters["dropped_queue_full"] += 1
                return False
            self._counters["enqueued"] += 1
            return True

    def note_capture_error(self, exc: BaseException) -> None:
        """Expose an extraction failure without raising into an SDK callback."""

        self._increment("capture_errors")
        self._set_error(exc)

    def health(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._counters)
            result.update(
                enabled=True,
                closed=self._closed,
                queue_capacity=self._queue.maxsize,
                queue_depth=self._queue.qsize(),
                last_error=self._last_error,
                path=str(self.path),
            )
            return result

    def _write(self, record: dict[str, Any]) -> None:
        record["host_write_monotonic_ns"] = time.monotonic_ns()
        try:
            encoded = json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            self._increment("serialization_errors")
            self._set_error(exc)
            return
        try:
            self._file.write(encoded + "\n")
        except (OSError, ValueError) as exc:
            self._increment("write_errors")
            self._set_error(exc)
            return
        self._increment("written")

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    break
                self._write(item)  # type: ignore[arg-type]
            finally:
                self._queue.task_done()

        # The health record is written after every previously accepted sample.
        # It bypasses the full queue during orderly shutdown.
        health = self.health()
        health["closed"] = True
        self._write(
            {
                "schema": SCHEMA_NAME,
                "schema_version": SCHEMA_VERSION,
                "record_type": "health",
                "closed_wall_time_ns": time.time_ns(),
                "health": health,
            }
        )
        try:
            self._file.flush()
        except (OSError, ValueError) as exc:
            self._increment("flush_errors")
            self._set_error(exc)
        try:
            self._file.close()
        except (OSError, ValueError) as exc:
            self._increment("flush_errors")
            self._set_error(exc)

    def close(self) -> dict[str, Any]:
        """Drain the bounded queue, append health, flush, and close once."""

        with self._lock:
            if self._closed:
                already_closed = True
            else:
                already_closed = False
                self._closed = True
        if already_closed:
            return self.health()
        # Shutdown is outside callback/motor-loop paths and is allowed to wait
        # for at most the already-bounded amount of accepted work.
        self._queue.put(_STOP)
        self._thread.join()
        return self.health()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False
