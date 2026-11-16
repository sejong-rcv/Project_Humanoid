"""Deterministic, transport-free one-step command sequencing.

The controller does not publish commands or infer that the robot is safe to
walk.  It only gates a requested planar velocity on fresh measured foot
clearance: by default command until lift and landing, then command zero while
settling. An opt-in experiment can instead zero immediately after confirmed
lift while retaining landing-based completion and settling.
Landing is a same-foot low-clearance/low-speed estimate. A periodic gait can
therefore begin lifting the opposite foot before this controller zeros.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Final


DIRECTIONS: Final[dict[str, tuple[int, int, int]]] = {
    "forward": (1, 0, 0),
    "backward": (-1, 0, 0),
    "left": (0, 1, 0),
    "right": (0, -1, 0),
    "turn_left": (0, 0, 1),
    "turn_right": (0, 0, -1),
}

_ZERO: Final[tuple[float, float, float]] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class StepConfig:
    forward_m_s: float = 0.25
    lateral_m_s: float = 0.4
    yaw_rad_s: float = 0.4
    lift_m: float = 0.015
    land_m: float = 0.006
    lift_dwell_s: float = 0.04
    land_dwell_s: float = 0.12
    min_swing_s: float = 0.15
    zero_dwell_s: float = 0.4
    settle_dwell_s: float = 0.15
    max_step_s: float = 4.0
    max_settle_s: float = 3.0
    max_sample_age_s: float = 0.3
    max_pending: int = 20
    stationary_m_s: float = 0.10
    zero_on_lift: bool = False

    def __post_init__(self) -> None:
        numeric = {
            key: value
            for key, value in asdict(self).items()
            if key not in ("max_pending", "zero_on_lift")
        }
        for name, value in numeric.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive finite number")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite number")
        if self.land_m >= self.lift_m:
            raise ValueError("land_m must be below lift_m to provide hysteresis")
        if self.max_step_s <= self.lift_dwell_s + self.min_swing_s + self.land_dwell_s:
            raise ValueError("max_step_s must allow lift, swing, and landing dwell")
        if self.max_settle_s <= max(self.zero_dwell_s, self.settle_dwell_s):
            raise ValueError("max_settle_s must allow zero and stable-feet dwell")
        if isinstance(self.max_pending, bool) or not isinstance(self.max_pending, int):
            raise ValueError("max_pending must be a positive integer")
        if self.max_pending <= 0:
            raise ValueError("max_pending must be a positive integer")
        if not isinstance(self.zero_on_lift, bool):
            raise ValueError("zero_on_lift must be a boolean")


@dataclass(frozen=True)
class FootSample:
    at: float
    heights_m: tuple[float, float]

    def __post_init__(self) -> None:
        if isinstance(self.at, bool) or not isinstance(self.at, (int, float)) or not math.isfinite(self.at):
            raise ValueError("sample time must be finite")
        try:
            heights = tuple(self.heights_m)
        except TypeError as exc:
            raise ValueError("heights_m must contain two finite clearances") from exc
        if len(heights) != 2 or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in heights
        ):
            raise ValueError("heights_m must contain two finite clearances")
        object.__setattr__(self, "at", float(self.at))
        object.__setattr__(self, "heights_m", (float(heights[0]), float(heights[1])))


class StepController:
    """A deterministic state machine; callers own timing and publication."""

    def __init__(self, config: StepConfig = StepConfig()) -> None:
        if not isinstance(config, StepConfig):
            raise TypeError("config must be StepConfig")
        self.config = config
        self.state = "DISABLED"
        self.enabled = False
        self.direction: str | None = None
        self.requested = 0
        self.completed = 0
        self.cancelled = 0
        self.reason: str | None = None
        self.command = _ZERO
        self.heights_m: tuple[float, float] | None = None
        self.active_foot: int | None = None

        self._pending: deque[str] = deque()
        self._ready = False
        self._last_now: float | None = None
        self._seen_sample_at: float | None = None
        self._last_sample: FootSample | None = None
        self._previous_sample: FootSample | None = None
        self._sample_contiguous = False
        self._stable_since: float | None = None
        self._state_since = 0.0
        self._step_started = 0.0
        self._lift_candidate: int | None = None
        self._lift_since: float | None = None
        self._swing_at: float | None = None
        self._land_since: float | None = None
        self._recovery_since: float | None = None

    @staticmethod
    def _time(now: float) -> float:
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("now must be finite")
        return float(now)

    def _observe_now(self, now: float) -> float:
        now = self._time(now)
        if self._last_now is not None and now < self._last_now:
            raise ValueError("now must be monotonic")
        self._last_now = now
        return now

    def enable(self, now: float) -> None:
        now = self._observe_now(now)
        if self.enabled:
            return
        self.enabled = True
        self.state = "WAIT_INPUT"
        self.reason = "awaiting fresh stable feet"
        self.command = _ZERO
        self.direction = None
        self.active_foot = None
        self._ready = False
        self._stable_since = None
        self._state_since = now
        self._last_sample = None
        self._seen_sample_at = None
        self._recovery_since = None

    def _velocity(self, direction: str) -> tuple[float, float, float]:
        x, y, yaw = DIRECTIONS[direction]
        return (
            x * self.config.forward_m_s,
            y * self.config.lateral_m_s,
            yaw * self.config.yaw_rad_s,
        )

    def request(self, direction: str, now: float) -> bool:
        now = self._observe_now(now)
        if self.enabled and self._sample_expired(now):
            self.suspend("foot sample stale", now)
            return False
        if direction not in DIRECTIONS or not self.enabled or not self._ready:
            return False

        if self.state == "IDLE":
            self.requested += 1
            self._start(direction, now)
            return True

        if self.state == "WAIT_LIFT" and direction != self.direction:
            return False
        if self.state not in ("WAIT_LIFT", "SWING", "ZERO"):
            return False
        if len(self._pending) >= self.config.max_pending:
            return False
        self._pending.append(direction)
        self.requested += 1
        return True

    def _start(self, direction: str, now: float) -> None:
        self.state = "WAIT_LIFT"
        self.direction = direction
        self.command = self._velocity(direction)
        self.reason = None
        self.active_foot = None
        self._state_since = now
        self._step_started = now
        self._lift_candidate = None
        self._lift_since = None
        self._swing_at = None
        self._land_since = None
        self._stable_since = None

    def _cancel_outstanding(self) -> None:
        active = int(self.state in ("WAIT_LIFT", "SWING"))
        self.cancelled += active + len(self._pending)
        self._pending.clear()

    def stop(self, reason: str, now: float) -> None:
        now = self._observe_now(now)
        self._cancel_outstanding()
        self.enabled = False
        self._ready = False
        self.state = "DISABLED"
        self.reason = str(reason)
        self.command = _ZERO
        self.direction = None
        self.active_foot = None
        self._state_since = now
        self._stable_since = None
        self._lift_candidate = None
        self._lift_since = None
        self._land_since = None
        self._recovery_since = None

    def suspend(self, reason: str, now: float) -> None:
        """Withdraw velocity for recoverable input loss without disabling."""
        now = self._observe_now(now)
        if not self.enabled:
            return
        if self.state != "WAIT_INPUT":
            self._cancel_outstanding()
        self.state = "WAIT_INPUT"
        self._ready = False
        self.reason = str(reason)
        self.command = _ZERO
        self.direction = None
        self.active_foot = None
        self._state_since = now
        self._last_sample = None
        self._seen_sample_at = None
        self._previous_sample = None
        self._sample_contiguous = False
        self._recovery_since = None
        self._reset_detection_dwell()

    def _fault(self, reason: str, now: float) -> None:
        self._cancel_outstanding()
        self.enabled = False
        self._ready = False
        self.state = "FAULT"
        self.reason = reason
        self.command = _ZERO
        self.direction = None
        self.active_foot = None
        self._state_since = now

    def fault(self, reason: str, now: float) -> None:
        """Enter a terminal fault for detector/runtime failures."""
        now = self._observe_now(now)
        self._fault(str(reason), now)

    def _sample_expired(self, now: float) -> bool:
        return self._last_sample is not None and now - self._last_sample.at > self.config.max_sample_age_s

    def _invalidate_readiness(self, *, reset_stability: bool = True) -> None:
        self._ready = False
        if reset_stability:
            self._stable_since = None
        if self.state == "IDLE":
            self.reason = "awaiting stable feet"

    def _reset_detection_dwell(self) -> None:
        self._stable_since = None
        self._lift_candidate = None
        self._lift_since = None
        self._land_since = None

    def _fresh_new_sample(self, sample: FootSample | None, now: float) -> FootSample | None:
        self._previous_sample = None
        self._sample_contiguous = False
        if sample is None:
            return None
        try:
            at = float(sample.at)
            heights = tuple(float(value) for value in sample.heights_m)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None
        if len(heights) != 2 or not math.isfinite(at) or not all(map(math.isfinite, heights)):
            return None
        if self._seen_sample_at is not None and at <= self._seen_sample_at:
            return None
        if at > now or now - at > self.config.max_sample_age_s:
            return None
        self._seen_sample_at = at
        fresh = FootSample(at, (heights[0], heights[1]))
        previous = self._last_sample
        contiguous = previous is not None and fresh.at - previous.at <= self.config.max_sample_age_s
        if previous is not None and not contiguous:
            self._reset_detection_dwell()
        self._last_sample = fresh
        self._previous_sample = previous
        self._sample_contiguous = contiguous
        self.heights_m = fresh.heights_m
        self._update_stability(previous, fresh, contiguous)
        return fresh

    def _update_stability(
        self,
        previous: FootSample | None,
        sample: FootSample,
        contiguous: bool,
    ) -> None:
        both_down = max(sample.heights_m) <= self.config.land_m
        stable = False
        if previous is not None and contiguous:
            dt = sample.at - previous.at
            if dt > 0.0:
                speed = max(abs(a - b) for a, b in zip(sample.heights_m, previous.heights_m)) / dt
                stable = both_down and max(previous.heights_m) <= self.config.land_m and speed <= self.config.stationary_m_s
        if stable:
            if self._stable_since is None:
                self._stable_since = previous.at  # type: ignore[union-attr]
        else:
            self._stable_since = None

    def _settled(self, sample: FootSample) -> bool:
        return self._stable_since is not None and sample.at - self._stable_since >= self.config.settle_dwell_s

    def update(
        self,
        sample: FootSample | None,
        now: float,
        permitted: bool = True,
        input_available: bool = True,
        unavailable_reason: str | None = None,
    ) -> tuple[float, float, float]:
        now = self._observe_now(now)
        if not permitted:
            if self.enabled or self.state == "FAULT":
                self.stop("not permitted", now)
            return _ZERO
        if not self.enabled:
            self.command = _ZERO
            return self.command

        if not input_available:
            self.suspend(unavailable_reason or "input unavailable", now)
            return self.command

        # Check the previously accepted sample before accepting a new one so
        # an unobserved gap cannot be bridged by a late recovery packet.
        if (
            self.state in ("WAIT_LIFT", "SWING", "ZERO", "IDLE") or self._ready
        ) and self._sample_expired(now):
            self.suspend("foot sample stale", now)
            return self.command

        fresh = self._fresh_new_sample(sample, now)

        if self.state == "WAIT_INPUT":
            self.command = _ZERO
            if fresh is None:
                # A duplicate can occur between 20 Hz ticks and does not
                # advance dwell. Explicit input loss resets recovery.
                if sample is None:
                    self.suspend(unavailable_reason or "foot sample unavailable", now)
                return self.command
            if self._recovery_since is None:
                self._recovery_since = now
            zero_done = now - self._recovery_since >= self.config.zero_dwell_s
            if zero_done and self._settled(fresh):
                self.state = "IDLE"
                self._ready = True
                self.reason = None
                self._state_since = now
            return self.command

        if self.state == "IDLE":
            self.command = _ZERO
            if fresh is not None and self._settled(fresh):
                self._ready = True
                self.reason = None
            elif fresh is not None:
                self._invalidate_readiness(reset_stability=False)
            elif self._sample_expired(now):
                self._invalidate_readiness()
            return self.command

        if self.state in ("WAIT_LIFT", "SWING") and now - self._step_started > self.config.max_step_s:
            self._fault("lift timeout" if self.state == "WAIT_LIFT" else "landing timeout", now)
            return self.command

        if self.state == "WAIT_LIFT":
            if fresh is not None:
                lifted = [index for index, height in enumerate(fresh.heights_m) if height >= self.config.lift_m]
                other_down = len(lifted) == 1 and fresh.heights_m[1 - lifted[0]] <= self.config.land_m
                candidate = lifted[0] if other_down else None
                if candidate is None:
                    self._lift_candidate = None
                    self._lift_since = None
                elif candidate != self._lift_candidate:
                    self._lift_candidate = candidate
                    self._lift_since = fresh.at
                elif self._lift_since is not None and fresh.at - self._lift_since >= self.config.lift_dwell_s:
                    self.active_foot = candidate
                    self.state = "SWING"
                    self._state_since = now
                    self._swing_at = fresh.at
                    self._land_since = None
                    if self.config.zero_on_lift:
                        self.command = _ZERO
            return self.command

        if self.state == "SWING":
            if self.config.zero_on_lift:
                self.command = _ZERO
            if fresh is not None and self.active_foot is not None and self._swing_at is not None:
                enough_swing = fresh.at - self._swing_at >= self.config.min_swing_s
                previous = self._previous_sample
                stable_landing = False
                if previous is not None and self._sample_contiguous:
                    dt = fresh.at - previous.at
                    speed = abs(fresh.heights_m[self.active_foot] - previous.heights_m[self.active_foot]) / dt
                    stable_landing = (
                        fresh.heights_m[self.active_foot] <= self.config.land_m
                        and previous.heights_m[self.active_foot] <= self.config.land_m
                        and speed <= self.config.stationary_m_s
                    )
                if enough_swing and stable_landing:
                    if self._land_since is None:
                        self._land_since = previous.at  # type: ignore[union-attr]
                    if fresh.at - self._land_since >= self.config.land_dwell_s:
                        self.completed += 1
                        self.state = "ZERO"
                        self.command = _ZERO
                        self.reason = "settling"
                        self._state_since = now
                        self.direction = None
                        self.active_foot = None
                        self._stable_since = None
                else:
                    self._land_since = None
            return self.command

        if self.state == "ZERO":
            self.command = _ZERO
            if now - self._state_since > self.config.max_settle_s:
                self._fault("settle timeout", now)
                return self.command
            zero_done = now - self._state_since >= self.config.zero_dwell_s
            if fresh is not None and zero_done and self._settled(fresh):
                if self._pending:
                    self._start(self._pending.popleft(), now)
                else:
                    self.state = "IDLE"
                    self.direction = None
                    self.active_foot = None
                    self.reason = None
                    self._state_since = now
            return self.command

        return _ZERO

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "enabled": self.enabled,
            "ready": self._ready,
            "direction": self.direction,
            "pending": len(self._pending),
            "pending_directions": list(self._pending),
            "requested": self.requested,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "reason": self.reason,
            "command": list(self.command),
            "heights_m": None if self.heights_m is None else list(self.heights_m),
            "active_foot": self.active_foot,
        }


__all__ = ["DIRECTIONS", "FootSample", "StepConfig", "StepController"]
