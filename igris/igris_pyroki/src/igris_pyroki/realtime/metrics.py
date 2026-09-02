"""Thread-safe scalar metrics for finite realtime benchmark sessions."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from threading import Lock

import numpy as np

from igris_pyroki.result import UpperBodyIKResult


def _percentile(values: Sequence[float], percentile: float) -> float:
    return 0.0 if not values else float(np.percentile(values, percentile))


@dataclass(frozen=True)
class RealtimeMetricsSnapshot:
    scheduled_samples: int
    source_dropouts: int
    produced_samples: int
    consumed_samples: int
    published_results: int
    dropped_samples: int
    failed_solves: int
    deadline_misses: int
    pending_samples: int
    solve_ms_p50: float
    solve_ms_p95: float
    solve_ms_p99: float
    solve_ms_max: float
    sample_age_ms_p50: float
    sample_age_ms_p95: float
    sample_age_ms_p99: float
    sample_age_ms_max: float
    max_hand_position_error_mm: float
    max_torso_position_error_mm: float

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


class RealtimeMetrics:
    def __init__(self, max_samples: int = 10_000) -> None:
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
            raise ValueError("max_samples must be a positive integer")
        self._lock = Lock()
        self._produced = 0
        self._consumed = 0
        self._published = 0
        self._dropped = 0
        self._failed = 0
        self._misses = 0
        self._solve_ms: deque[float] = deque(maxlen=max_samples)
        self._age_ms: deque[float] = deque(maxlen=max_samples)
        self._max_hand_mm = 0.0
        self._max_torso_mm = 0.0

    def record_publish(self, overwritten: bool) -> None:
        with self._lock:
            self._produced += 1
            self._dropped += int(overwritten)

    def record_consumed(self) -> None:
        with self._lock:
            self._consumed += 1

    def record_result(
        self,
        result: UpperBodyIKResult,
        *,
        solve_ms: float,
        sample_age_ms: float,
        deadline_ms: float,
    ) -> None:
        diagnostics = result.diagnostics
        with self._lock:
            self._solve_ms.append(float(solve_ms))
            self._age_ms.append(float(sample_age_ms))
            self._misses += int(solve_ms > deadline_ms)
            self._failed += int(not result.success)
            if diagnostics is not None:
                self._max_hand_mm = max(
                    self._max_hand_mm,
                    diagnostics.max_hand_position_error_m * 1000.0,
                )
                self._max_torso_mm = max(
                    self._max_torso_mm,
                    diagnostics.torso_position_error_m * 1000.0,
                )

    def record_published(self) -> None:
        with self._lock:
            self._published += 1

    def snapshot(
        self,
        pending_samples: int,
        *,
        scheduled_samples: int = 0,
        source_dropouts: int = 0,
    ) -> RealtimeMetricsSnapshot:
        with self._lock:
            solve = list(self._solve_ms)
            age = list(self._age_ms)
            return RealtimeMetricsSnapshot(
                scheduled_samples=int(scheduled_samples),
                source_dropouts=int(source_dropouts),
                produced_samples=self._produced,
                consumed_samples=self._consumed,
                published_results=self._published,
                dropped_samples=self._dropped,
                failed_solves=self._failed,
                deadline_misses=self._misses,
                pending_samples=int(pending_samples),
                solve_ms_p50=_percentile(solve, 50.0),
                solve_ms_p95=_percentile(solve, 95.0),
                solve_ms_p99=_percentile(solve, 99.0),
                solve_ms_max=max(solve, default=0.0),
                sample_age_ms_p50=_percentile(age, 50.0),
                sample_age_ms_p95=_percentile(age, 95.0),
                sample_age_ms_p99=_percentile(age, 99.0),
                sample_age_ms_max=max(age, default=0.0),
                max_hand_position_error_mm=self._max_hand_mm,
                max_torso_position_error_mm=self._max_torso_mm,
            )
