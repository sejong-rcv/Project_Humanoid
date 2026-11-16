"""Passive DDS readiness checks before any real-robot LowCmd publication."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import numpy as np

from igris_pyroki.robot.types import LowCmdSnapshot, LowStateSnapshot


@dataclass(frozen=True)
class PreflightConfig:
    stream_timeout_s: float = 0.10
    capture_position_tolerance_rad: float = 0.20
    capture_feedforward_tolerance: float = 1.0e-6
    expected_observation_s: float = 0.02
    minimum_rate_hz: float = 20.0
    maximum_interarrival_gap_s: float = 0.10
    minimum_samples: int = 2
    require_progressing_sequence: bool = True

    def __post_init__(self) -> None:
        for name in (
            "stream_timeout_s",
            "capture_position_tolerance_rad",
            "expected_observation_s",
            "minimum_rate_hz",
            "maximum_interarrival_gap_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        tolerance = float(self.capture_feedforward_tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(
                "capture_feedforward_tolerance must be finite and non-negative"
            )
        object.__setattr__(self, "capture_feedforward_tolerance", tolerance)
        if (
            isinstance(self.minimum_samples, bool)
            or not isinstance(self.minimum_samples, int)
            or self.minimum_samples < 2
        ):
            raise ValueError("minimum_samples must be an integer of at least two")
        if not isinstance(self.require_progressing_sequence, bool):
            raise ValueError("require_progressing_sequence must be a bool")


@dataclass(frozen=True)
class PreflightReport:
    ready: bool
    reasons: tuple[str, ...]
    lowcmd_count: int
    lowstate_count: int
    sequence_span: int | None
    lowcmd_age_s: float | None
    lowstate_age_s: float | None
    max_position_error_rad: float | None
    max_abs_dq: float | None
    max_abs_tau: float | None
    lowcmd_rate_hz: float | None
    lowstate_rate_hz: float | None
    max_lowcmd_gap_s: float | None
    max_lowstate_gap_s: float | None


class RealRobotPreflight:
    """Accumulate LowCmd/LowState observations without creating a publisher."""

    def __init__(self, config: PreflightConfig | None = None) -> None:
        self.config = PreflightConfig() if config is None else config
        if not isinstance(self.config, PreflightConfig):
            raise ValueError("config must be a PreflightConfig")
        self._lock = threading.RLock()
        self._latest_command: LowCmdSnapshot | None = None
        self._latest_state: LowStateSnapshot | None = None
        self._command_count = 0
        self._state_count = 0
        self._first_sequence: int | None = None
        self._last_sequence: int | None = None
        self._non_pjs_seen = False
        self._sequence_anomaly = False
        self._max_abs_dq = 0.0
        self._max_abs_tau = 0.0
        self._first_command_s: float | None = None
        self._first_state_s: float | None = None
        self._previous_command_s: float | None = None
        self._previous_state_s: float | None = None
        self._max_command_gap_s = 0.0
        self._max_state_gap_s = 0.0

    def on_lowcmd(self, snapshot: LowCmdSnapshot) -> None:
        if not isinstance(snapshot, LowCmdSnapshot):
            raise ValueError("snapshot must be a LowCmdSnapshot")
        with self._lock:
            self._latest_command = snapshot
            self._command_count += 1
            if self._first_sequence is None:
                self._first_sequence = snapshot.sequence
                self._first_command_s = snapshot.received_at_s
            elif self._last_sequence is not None:
                delta = (snapshot.sequence - self._last_sequence) % (2**32)
                if delta != 1:
                    self._sequence_anomaly = True
            self._last_sequence = snapshot.sequence
            if self._previous_command_s is not None:
                gap = snapshot.received_at_s - self._previous_command_s
                if gap < 0.0:
                    self._sequence_anomaly = True
                else:
                    self._max_command_gap_s = max(self._max_command_gap_s, gap)
            self._previous_command_s = snapshot.received_at_s
            self._non_pjs_seen = self._non_pjs_seen or not bool(
                np.all(snapshot.kinematic_modes == 1)
            )
            self._max_abs_dq = max(
                self._max_abs_dq, float(np.max(np.abs(snapshot.dq)))
            )
            self._max_abs_tau = max(
                self._max_abs_tau, float(np.max(np.abs(snapshot.tau)))
            )

    def on_lowstate(self, snapshot: LowStateSnapshot) -> None:
        if not isinstance(snapshot, LowStateSnapshot):
            raise ValueError("snapshot must be a LowStateSnapshot")
        with self._lock:
            self._latest_state = snapshot
            self._state_count += 1
            if self._first_state_s is None:
                self._first_state_s = snapshot.received_at_s
            if self._previous_state_s is not None:
                gap = snapshot.received_at_s - self._previous_state_s
                if gap >= 0.0:
                    self._max_state_gap_s = max(self._max_state_gap_s, gap)
            self._previous_state_s = snapshot.received_at_s

    def finish(self, *, now_s: float) -> PreflightReport:
        now = float(now_s)
        if not math.isfinite(now) or now < 0.0:
            raise ValueError("now_s must be finite and non-negative")
        with self._lock:
            command = self._latest_command
            state = self._latest_state
            if command is None and state is None:
                return PreflightReport(
                    False,
                    ("lowcmd_missing", "lowstate_missing"),
                    0,
                    0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )

            reasons: list[str] = []
            if command is None:
                reasons.append("lowcmd_missing")
            elif self._command_count < self.config.minimum_samples:
                reasons.append("lowcmd_samples_insufficient")
            if state is None:
                reasons.append("lowstate_missing")
            elif self._state_count < self.config.minimum_samples:
                reasons.append("lowstate_samples_insufficient")

            lowcmd_age = None if command is None else max(0.0, now - command.received_at_s)
            lowstate_age = None if state is None else max(0.0, now - state.received_at_s)
            if lowcmd_age is not None and lowcmd_age > self.config.stream_timeout_s:
                reasons.append("lowcmd_stale")
            if lowstate_age is not None and lowstate_age > self.config.stream_timeout_s:
                reasons.append("lowstate_stale")

            sequence_span = self._sequence_span_locked()
            if self.config.require_progressing_sequence:
                if command is not None and (
                    sequence_span is None or sequence_span == 0
                ):
                    reasons.append("lowcmd_sequence_not_progressing")
                elif command is not None and self._sequence_anomaly:
                    reasons.append("lowcmd_sequence_anomaly")
            if command is not None and self._non_pjs_seen:
                reasons.append("kinematic_mode_not_pjs")

            position_error = None
            if command is not None and state is not None:
                position_error = float(np.max(np.abs(command.q - state.q_joint)))
                if position_error > self.config.capture_position_tolerance_rad:
                    reasons.append("position_mismatch")
            max_abs_dq = None if command is None else self._max_abs_dq
            max_abs_tau = None if command is None else self._max_abs_tau
            if (
                max_abs_dq is not None
                and max_abs_dq > self.config.capture_feedforward_tolerance
            ):
                reasons.append("nonzero_dq")
            if (
                max_abs_tau is not None
                and max_abs_tau > self.config.capture_feedforward_tolerance
            ):
                reasons.append("nonzero_tau")

            command_span = self._observation_span(
                self._first_command_s, self._previous_command_s
            )
            state_span = self._observation_span(
                self._first_state_s, self._previous_state_s
            )
            required_span = self.config.expected_observation_s * 0.8
            lowcmd_rate = self._rate(self._command_count, command_span)
            lowstate_rate = self._rate(self._state_count, state_span)
            if command is not None and command_span < required_span:
                reasons.append("lowcmd_observation_too_short")
            if state is not None and state_span < required_span:
                reasons.append("lowstate_observation_too_short")
            if (
                lowcmd_rate is not None
                and lowcmd_rate < self.config.minimum_rate_hz
                and not math.isclose(
                    lowcmd_rate,
                    self.config.minimum_rate_hz,
                    rel_tol=1.0e-6,
                    abs_tol=1.0e-9,
                )
            ):
                reasons.append("lowcmd_rate_too_low")
            if (
                lowstate_rate is not None
                and lowstate_rate < self.config.minimum_rate_hz
                and not math.isclose(
                    lowstate_rate,
                    self.config.minimum_rate_hz,
                    rel_tol=1.0e-6,
                    abs_tol=1.0e-9,
                )
            ):
                reasons.append("lowstate_rate_too_low")
            if (
                self._command_count >= 2
                and self._max_command_gap_s
                > self.config.maximum_interarrival_gap_s
            ):
                reasons.append("lowcmd_gap_too_large")
            if (
                self._state_count >= 2
                and self._max_state_gap_s > self.config.maximum_interarrival_gap_s
            ):
                reasons.append("lowstate_gap_too_large")

            return PreflightReport(
                not reasons,
                tuple(reasons),
                self._command_count,
                self._state_count,
                sequence_span,
                lowcmd_age,
                lowstate_age,
                position_error,
                max_abs_dq,
                max_abs_tau,
                lowcmd_rate,
                lowstate_rate,
                None if self._command_count < 2 else self._max_command_gap_s,
                None if self._state_count < 2 else self._max_state_gap_s,
            )

    def _sequence_span_locked(self) -> int | None:
        if self._first_sequence is None or self._last_sequence is None:
            return None
        return (self._last_sequence - self._first_sequence) % (2**32)

    @staticmethod
    def _observation_span(first: float | None, last: float | None) -> float:
        if first is None or last is None:
            return 0.0
        return max(0.0, last - first)

    @staticmethod
    def _rate(count: int, span: float) -> float | None:
        if count < 2 or span <= 0.0:
            return None
        return (count - 1) / span
