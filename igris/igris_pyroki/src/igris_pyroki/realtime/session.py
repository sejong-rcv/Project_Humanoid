"""Latest-only asynchronous upper-body IK worker."""

from __future__ import annotations

from collections.abc import Callable
import math
from threading import Lock, Thread
import time
from typing import Protocol

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import UpperBodyPoses
from igris_pyroki.realtime.mailbox import LatestSampleMailbox
from igris_pyroki.realtime.metrics import RealtimeMetrics, RealtimeMetricsSnapshot
from igris_pyroki.realtime.types import TrackerSample
from igris_pyroki.result import UpperBodyIKResult


class _RealtimeSolver(Protocol):
    def default_configuration(self) -> RobotConfiguration: ...
    def warmup(self, configuration: RobotConfiguration) -> None: ...
    def solve(
        self, configuration: RobotConfiguration, targets: UpperBodyPoses
    ) -> UpperBodyIKResult: ...


ResultCallback = Callable[[TrackerSample, UpperBodyIKResult], None]


class RealtimeIKSession:
    """Run one warmed IK solver without ever queueing stale tracker samples."""

    def __init__(
        self,
        ik: _RealtimeSolver,
        *,
        ik_deadline_ms: float = 16.67,
        on_result: ResultCallback | None = None,
        on_processed: ResultCallback | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        for name in ("default_configuration", "warmup", "solve"):
            if not callable(getattr(ik, name, None)):
                raise ValueError(f"ik must provide {name}()")
        deadline = float(ik_deadline_ms)
        if not math.isfinite(deadline) or deadline <= 0.0:
            raise ValueError("ik_deadline_ms must be finite and positive")
        if on_result is not None and not callable(on_result):
            raise ValueError("on_result must be callable")
        if on_processed is not None and not callable(on_processed):
            raise ValueError("on_processed must be callable")
        if not callable(clock_ns):
            raise ValueError("clock_ns must be callable")
        self.ik = ik
        self.ik_deadline_ms = deadline
        self.on_result = on_result
        self.on_processed = on_processed
        self.clock_ns = clock_ns
        self._mailbox = LatestSampleMailbox()
        self._metrics = RealtimeMetrics()
        self._state_lock = Lock()
        self._thread: Thread | None = None
        self._started = False
        self._closed = False
        self._last_input_sequence = -1
        self._exception: BaseException | None = None

    def start(self) -> None:
        with self._state_lock:
            if self._started:
                raise RuntimeError("session has already started")
            self.ik.warmup(self.ik.default_configuration())
            self._started = True
            self._thread = Thread(
                target=self._run,
                name="igris-realtime-ik",
                daemon=False,
            )
            self._thread.start()

    def publish(self, sample: TrackerSample) -> None:
        if not isinstance(sample, TrackerSample):
            raise ValueError("sample must be a TrackerSample")
        with self._state_lock:
            if not self._started:
                raise RuntimeError("session has not started")
            if self._closed:
                raise RuntimeError("session is closed")
            if sample.sequence <= self._last_input_sequence:
                raise ValueError("sample sequence must be strictly increasing")
            self._last_input_sequence = sample.sequence
            overwritten = self._mailbox.publish(sample)
            self._metrics.record_publish(overwritten)

    def close(self) -> None:
        with self._state_lock:
            if not self._started:
                raise RuntimeError("session has not started")
            if not self._closed:
                self._closed = True
                self._mailbox.close()

    def join(self, timeout: float | None = None) -> None:
        with self._state_lock:
            thread = self._thread
        if thread is None:
            raise RuntimeError("session has not started")
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError("realtime IK worker did not stop before timeout")
        if self._exception is not None:
            raise self._exception

    def snapshot(self) -> RealtimeMetricsSnapshot:
        return self._metrics.snapshot(self._mailbox.pending_count)

    def _run(self) -> None:
        try:
            while True:
                sample = self._mailbox.take()
                if sample is None:
                    return
                self._metrics.record_consumed()
                started_ns = self.clock_ns()
                result = self.ik.solve(sample.reference, sample.targets)
                ended_ns = self.clock_ns()
                diagnostics = result.diagnostics
                measured_ms = max(0.0, (ended_ns - started_ns) / 1_000_000.0)
                solve_ms = (
                    diagnostics.solve_time_s * 1000.0
                    if diagnostics is not None
                    else measured_ms
                )
                sample_age_ms = max(
                    0.0, ended_ns / 1_000_000.0 - sample.captured_at_s * 1000.0
                )
                self._metrics.record_result(
                    result,
                    solve_ms=solve_ms,
                    sample_age_ms=sample_age_ms,
                    deadline_ms=self.ik_deadline_ms,
                )
                if self.on_processed is not None:
                    self.on_processed(sample, result)
                if result.success:
                    if self.on_result is not None:
                        self.on_result(sample, result)
                    self._metrics.record_published()
        except BaseException as exc:
            self._exception = exc
            self._mailbox.close()
