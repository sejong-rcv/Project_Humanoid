"""Background construction of a contiguous, collision-checked approach path."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Literal

import numpy as np

from igris_pyroki.configuration import RobotConfiguration


def _ratio(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("ratio must be a finite value within [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("ratio must be a finite value within [0, 1]")
    return round(result, 6)


def _interpolate(
    start: RobotConfiguration,
    end: RobotConfiguration,
    fraction: float,
) -> RobotConfiguration:
    alpha = min(max(float(fraction), 0.0), 1.0)
    return RobotConfiguration.from_sdk(
        start.q_sdk + alpha * (end.q_sdk - start.q_sdk)
    )


@dataclass(frozen=True)
class CertifiedApproachSegment:
    """One adjacent, collision-checked segment in approach-ratio space."""

    start_ratio: float
    end_ratio: float
    start_configuration: RobotConfiguration
    end_configuration: RobotConfiguration
    waypoint_configuration: RobotConfiguration | None
    mode: Literal["direct", "detour"]
    min_collision_distance_m: float
    route: Any

    def __post_init__(self) -> None:
        start = _ratio(self.start_ratio)
        end = _ratio(self.end_ratio)
        if end <= start:
            raise ValueError("segment end_ratio must be greater than start_ratio")
        if not isinstance(self.start_configuration, RobotConfiguration):
            raise ValueError("start_configuration must be a RobotConfiguration")
        if not isinstance(self.end_configuration, RobotConfiguration):
            raise ValueError("end_configuration must be a RobotConfiguration")
        if self.mode not in ("direct", "detour"):
            raise ValueError("segment mode must be direct or detour")
        if self.mode == "detour" and not isinstance(
            self.waypoint_configuration, RobotConfiguration
        ):
            raise ValueError("detour segment requires a waypoint_configuration")
        clearance = float(self.min_collision_distance_m)
        if not math.isfinite(clearance):
            raise ValueError("min_collision_distance_m must be finite")
        object.__setattr__(self, "start_ratio", start)
        object.__setattr__(self, "end_ratio", end)
        object.__setattr__(self, "min_collision_distance_m", clearance)

    def sample(self, ratio: float) -> RobotConfiguration:
        """Interpolate this already-checked route without invoking IK."""

        requested = _ratio(ratio)
        local = (requested - self.start_ratio) / (
            self.end_ratio - self.start_ratio
        )
        if self.waypoint_configuration is None:
            return _interpolate(
                self.start_configuration,
                self.end_configuration,
                local,
            )
        if local <= 0.5:
            return _interpolate(
                self.start_configuration,
                self.waypoint_configuration,
                2.0 * local,
            )
        return _interpolate(
            self.waypoint_configuration,
            self.end_configuration,
            2.0 * local - 1.0,
        )


@dataclass(frozen=True)
class CertifiedApproachTrajectory:
    """Immutable contiguous prefix safe for command-side lookup."""

    generation: int
    initial_configuration: RobotConfiguration
    segments: tuple[CertifiedApproachSegment, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.initial_configuration, RobotConfiguration):
            raise ValueError("initial_configuration must be a RobotConfiguration")
        previous_ratio = 0.0
        previous_configuration = self.initial_configuration
        for segment in self.segments:
            if abs(segment.start_ratio - previous_ratio) > 1.0e-9:
                raise ValueError("trajectory segments must be ratio-contiguous")
            if not np.array_equal(
                segment.start_configuration.q_sdk,
                previous_configuration.q_sdk,
            ):
                raise ValueError("trajectory segments must be configuration-contiguous")
            previous_ratio = segment.end_ratio
            previous_configuration = segment.end_configuration

    @property
    def safe_max_ratio(self) -> float:
        return self.segments[-1].end_ratio if self.segments else 0.0

    @property
    def min_collision_distance_m(self) -> float:
        if not self.segments:
            return math.inf
        return min(segment.min_collision_distance_m for segment in self.segments)

    def clamp_ratio(self, requested_ratio: float) -> float:
        return min(_ratio(requested_ratio), self.safe_max_ratio)

    def segment_for_ratio(
        self,
        requested_ratio: float,
    ) -> CertifiedApproachSegment | None:
        ratio = self.clamp_ratio(requested_ratio)
        if ratio <= 0.0 or not self.segments:
            return None
        index = bisect_left(
            tuple(segment.end_ratio for segment in self.segments),
            ratio,
        )
        return self.segments[min(index, len(self.segments) - 1)]

    def sample(self, requested_ratio: float) -> RobotConfiguration:
        """Return a clamped O(log N) joint-space sample with no solver work."""

        ratio = self.clamp_ratio(requested_ratio)
        segment = self.segment_for_ratio(ratio)
        if segment is None:
            return self.initial_configuration
        return segment.sample(ratio)


@dataclass(frozen=True)
class BackgroundApproachSnapshot:
    """Immutable view of the currently published planning generation."""

    generation: int
    requested_ratio: float
    planned_ratio: float | None
    previewed_ratio: float | None
    preview_route: Any | None
    preview_configuration: RobotConfiguration | None
    trajectory: CertifiedApproachTrajectory | None
    safe_max_ratio: float | None
    blocked_ratio: float | None
    completed_count: int
    pending_count: int
    planning: bool
    last_error: str | None
    full_range_max_ratio: float = 1.0
    planning_elapsed_s: float = 0.0
    deadline_exceeded: bool = False
    lookahead_ratio: float = 1.0
    timing_totals: dict[str, float] = field(default_factory=dict)


class BackgroundApproachPlanner:
    """Build a sequential collision-checked trajectory without blocking UI."""

    def __init__(
        self,
        solve_route: Callable[[Any, RobotConfiguration, float], Any],
        *,
        coarse_step: float = 0.05,
        lookahead_ratio: float = 1.0,
        planning_deadline_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not callable(solve_route):
            raise ValueError("solve_route must be callable")
        step = float(coarse_step)
        if not math.isfinite(step) or not 0.0 < step <= 1.0:
            raise ValueError("coarse_step must be finite and within (0, 1]")
        lookahead = _ratio(lookahead_ratio)
        if lookahead <= 0.0:
            raise ValueError("lookahead_ratio must be within (0, 1]")
        deadline = (
            None if planning_deadline_s is None else float(planning_deadline_s)
        )
        if deadline is not None and (
            not math.isfinite(deadline) or deadline <= 0.0
        ):
            raise ValueError("planning_deadline_s must be finite and positive")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self._solve_route = solve_route
        self._coarse_step = step
        self._full_range_max_ratio = 1.0
        self._lookahead_ratio = lookahead
        self._planning_deadline_s = deadline
        self._clock = clock
        self._condition = threading.Condition()
        self._generation = 0
        self._anchor: Any | None = None
        self._initial_configuration: RobotConfiguration | None = None
        self._requested_ratio = 0.0
        self._pending: list[float] = []
        self._inflight: tuple[int, float] | None = None
        self._segments: list[CertifiedApproachSegment] = []
        self._blocked_ratio: float | None = None
        self._errors: dict[float, str] = {}
        self._timing_totals: dict[str, float] = {}
        self._planning_started_s: float | None = None
        self._planning_elapsed_s = 0.0
        self._deadline_exceeded = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="igris-palm-approach-planner",
            daemon=True,
        )
        self._thread.start()

    def _scheduled_max_locked(self) -> float:
        values = [
            self._segments[-1].end_ratio if self._segments else 0.0,
            self._inflight[1]
            if self._inflight is not None
            and self._inflight[0] == self._generation
            else 0.0,
            self._pending[-1] if self._pending else 0.0,
        ]
        return max(values)

    def _extend_pending_locked(self, horizon: float) -> bool:
        target = min(self._full_range_max_ratio, _ratio(horizon))
        start = self._scheduled_max_locked()
        if target <= start + 1.0e-9:
            return False
        values: list[float] = []
        ratio = start
        while ratio + self._coarse_step < target - 1.0e-9:
            ratio = round(ratio + self._coarse_step, 6)
            values.append(ratio)
        values.append(target)
        self._pending.extend(dict.fromkeys(values))
        return True

    def _requested_horizon_locked(self) -> float:
        return min(
            self._full_range_max_ratio,
            self._requested_ratio + self._lookahead_ratio,
        )

    def rebuild(
        self,
        anchor: Any,
        *,
        initial_configuration: RobotConfiguration,
        requested_ratio: float = 0.0,
    ) -> int:
        """Invalidate old work and start a contiguous generation."""

        requested = _ratio(requested_ratio)
        if not isinstance(initial_configuration, RobotConfiguration):
            raise ValueError("initial_configuration must be a RobotConfiguration")
        with self._condition:
            if self._closed:
                raise RuntimeError("background planner is closed")
            self._generation += 1
            self._anchor = anchor
            self._initial_configuration = initial_configuration
            self._requested_ratio = requested
            self._segments.clear()
            self._blocked_ratio = None
            self._errors.clear()
            self._timing_totals.clear()
            self._planning_started_s = self._clock()
            self._planning_elapsed_s = 0.0
            self._deadline_exceeded = False
            self._pending.clear()
            self._extend_pending_locked(self._requested_horizon_locked())
            generation = self._generation
            self._condition.notify_all()
            return generation

    def request(self, requested_ratio: float) -> None:
        """Update the desired lookup ratio and return immediately."""

        requested = _ratio(requested_ratio)
        with self._condition:
            if self._closed:
                raise RuntimeError("background planner is closed")
            previous_horizon = self._scheduled_max_locked()
            self._requested_ratio = requested
            if (
                self._blocked_ratio is None
                and not self._errors
                and self._requested_horizon_locked() > previous_horizon + 1.0e-9
            ):
                was_idle = not self._pending and self._inflight is None
                if self._extend_pending_locked(self._requested_horizon_locked()):
                    if was_idle:
                        self._planning_started_s = self._clock()
                        self._planning_elapsed_s = 0.0
                        self._deadline_exceeded = False
                    self._condition.notify_all()

    def _trajectory_locked(self) -> CertifiedApproachTrajectory | None:
        if self._initial_configuration is None:
            return None
        return CertifiedApproachTrajectory(
            generation=self._generation,
            initial_configuration=self._initial_configuration,
            segments=tuple(self._segments),
        )

    def snapshot(self) -> BackgroundApproachSnapshot:
        with self._condition:
            trajectory = self._trajectory_locked()
            safe_max = (
                trajectory.safe_max_ratio if trajectory is not None else None
            )
            planned = (
                min(self._requested_ratio, safe_max)
                if safe_max is not None
                else None
            )
            segment = (
                trajectory.segment_for_ratio(planned)
                if trajectory is not None and planned is not None
                else None
            )
            # The start is covered by the first certified segment. Retain its
            # route metadata for downstream Twist while sampling exactly q(0).
            if planned == 0.0 and trajectory is not None and trajectory.segments:
                segment = trajectory.segments[0]
            current_inflight = (
                self._inflight is not None
                and self._inflight[0] == self._generation
            )
            planning = bool(self._pending) or current_inflight
            elapsed = self._planning_elapsed_s
            if planning and self._planning_started_s is not None:
                elapsed = max(0.0, self._clock() - self._planning_started_s)
            return BackgroundApproachSnapshot(
                generation=self._generation,
                requested_ratio=self._requested_ratio,
                planned_ratio=planned,
                previewed_ratio=planned,
                preview_route=segment.route if segment is not None else None,
                preview_configuration=(
                    trajectory.sample(planned)
                    if trajectory is not None and planned is not None
                    else None
                ),
                trajectory=trajectory,
                safe_max_ratio=safe_max,
                blocked_ratio=self._blocked_ratio,
                completed_count=(
                    len(self._segments)
                    + int(self._blocked_ratio is not None)
                    + len(self._errors)
                ),
                pending_count=len(self._pending) + int(current_inflight),
                planning=planning,
                last_error=(
                    self._errors[max(self._errors)] if self._errors else None
                ),
                full_range_max_ratio=self._full_range_max_ratio,
                planning_elapsed_s=elapsed,
                deadline_exceeded=self._deadline_exceeded,
                timing_totals=dict(self._timing_totals),
                lookahead_ratio=self._lookahead_ratio,
            )

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed
                    or (
                        self._anchor is not None
                        and self._initial_configuration is not None
                        and bool(self._pending)
                    )
                )
                if self._closed:
                    return
                generation = self._generation
                anchor = self._anchor
                ratio = self._pending.pop(0)
                start_ratio = (
                    self._segments[-1].end_ratio if self._segments else 0.0
                )
                start_configuration = (
                    self._segments[-1].end_configuration
                    if self._segments
                    else self._initial_configuration
                )
                planning_started_s = self._planning_started_s
                self._inflight = (generation, ratio)

            route = None
            error = None
            route_started_s = self._clock()
            try:
                route = self._solve_route(anchor, start_configuration, ratio)
                if bool(getattr(route, "success", False)):
                    mode = str(getattr(route, "mode", ""))
                    segment = CertifiedApproachSegment(
                        start_ratio=start_ratio,
                        end_ratio=ratio,
                        start_configuration=start_configuration,
                        end_configuration=route.configuration,
                        waypoint_configuration=getattr(
                            route, "waypoint_configuration", None
                        ),
                        mode=mode,
                        min_collision_distance_m=float(
                            route.min_collision_distance_m
                        ),
                        route=route,
                    )
                else:
                    segment = None
            except Exception as exc:  # Keep the UI alive; expose the failure.
                error = f"{type(exc).__name__}: {exc}"
                segment = None
            route_wall_s = max(0.0, self._clock() - route_started_s)

            with self._condition:
                if generation == self._generation and not self._closed:
                    for name, value in (("worker_wall_s", route_wall_s),
                                        ("worker_calls", 1),
                                        ("failed_wall_s", route_wall_s if error else 0.0)):
                        self._timing_totals[name] = self._timing_totals.get(name, 0) + value
                    timing = getattr(route, "timing", None)
                    if timing is not None:
                        for name in ("total_s", "ik_s", "collision_s", "detour_s",
                                     "ik_calls", "path_checks"):
                            self._timing_totals[name] = (
                                self._timing_totals.get(name, 0) + getattr(timing, name)
                            )
                    elapsed = (
                        0.0
                        if planning_started_s is None
                        else max(0.0, self._clock() - planning_started_s)
                    )
                    if error is not None:
                        self._errors[ratio] = error
                        self._pending.clear()
                    elif segment is None:
                        self._blocked_ratio = ratio
                        self._pending.clear()
                    else:
                        self._segments.append(segment)
                    if (
                        self._planning_deadline_s is not None
                        and elapsed > self._planning_deadline_s
                    ):
                        self._deadline_exceeded = True
                        self._pending.clear()
                    if not self._pending:
                        self._planning_elapsed_s = elapsed
                if self._inflight == (generation, ratio):
                    self._inflight = None
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._pending.clear()
            self._condition.notify_all()
        self._thread.join(timeout=0.5)
