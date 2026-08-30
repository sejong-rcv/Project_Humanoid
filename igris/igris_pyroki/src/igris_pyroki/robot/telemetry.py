"""Short fault-time telemetry for real-robot handover diagnostics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from igris_pyroki.robot.types import ControlState, SessionStatus


@dataclass(frozen=True)
class _Sample:
    time_s: float
    status: SessionStatus


class FaultTelemetry:
    """Record a short status window and emit it once on a fault transition."""

    def __init__(self, *, sample_period_s: float = 0.1, window_s: float = 5.0):
        for name, value in (
            ("sample_period_s", sample_period_s),
            ("window_s", window_s),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        self.sample_period_s = float(sample_period_s)
        self.window_s = float(window_s)
        self._samples: deque[_Sample] = deque()
        self._last_sample_s: float | None = None
        self._last_state: ControlState | None = None

    def observe(self, now_s: float, status: SessionStatus) -> tuple[str, ...]:
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError("now_s must be finite")
        if not isinstance(status, SessionStatus):
            raise ValueError("status must be a SessionStatus")
        fault_transition = (
            status.state is ControlState.FAULT_LOCKED
            and self._last_state is not ControlState.FAULT_LOCKED
        )
        if (
            self._last_sample_s is None
            or now - self._last_sample_s >= self.sample_period_s
            or fault_transition
        ):
            self._samples.append(_Sample(now, status))
            self._last_sample_s = now
            cutoff = now - self.window_s
            while self._samples and self._samples[0].time_s < cutoff:
                self._samples.popleft()
        self._last_state = status.state
        if not fault_transition:
            return ()

        lines = (
            "FAULT TELEMETRY "
            f"reason={status.fault_reason or 'unknown'} window={self.window_s:g}s"
        ,)
        previous: _Sample | None = None
        output = list(lines)
        for sample in self._samples:
            elapsed = sample.time_s - self._samples[0].time_s
            if previous is None or sample.time_s <= previous.time_s:
                publish_rate = "--"
                miss_delta = 0
            else:
                delta_s = sample.time_s - previous.time_s
                publish_rate = (
                    f"{(sample.status.publish_count - previous.status.publish_count) / delta_s:.1f}"
                )
                miss_delta = (
                    sample.status.deadline_miss_count
                    - previous.status.deadline_miss_count
                )
            output.append(
                f"t={elapsed:5.2f}s state={sample.status.state.name} "
                f"published={sample.status.publish_count} pub_hz={publish_rate} "
                f"misses={sample.status.deadline_miss_count} "
                f"miss_delta={miss_delta} "
                f"recent={sample.status.recent_deadline_miss_count} "
                f"lowcmd_age_ms={self._milliseconds(sample.status.lowcmd_age_s)} "
                f"lowstate_age_ms={self._milliseconds(sample.status.lowstate_age_s)}"
            )
            previous = sample
        return tuple(output)

    @staticmethod
    def _milliseconds(value_s: float | None) -> str:
        return "--" if value_s is None else f"{value_s * 1000.0:.3f}"
