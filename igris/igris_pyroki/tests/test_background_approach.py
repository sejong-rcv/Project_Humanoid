from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import numpy as np

from igris_pyroki.configuration import RobotConfiguration


def _configuration(value: float) -> RobotConfiguration:
    q = np.zeros(31)
    q[0] = value
    return RobotConfiguration.from_sdk(q)


@dataclass(frozen=True)
class RouteStub:
    anchor: str
    ratio: float
    configuration: RobotConfiguration
    waypoint_configuration: RobotConfiguration | None = None
    min_collision_distance_m: float = 0.01
    mode: str = "direct"

    @property
    def success(self) -> bool:
        return self.mode != "blocked"


def _wait_for(predicate, timeout_s: float = 1.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    raise AssertionError("background planner did not reach the expected state")


def test_planner_builds_one_contiguous_trajectory_from_previous_endpoint() -> None:
    """Each solve must start at the preceding certified endpoint."""

    from igris_pyroki.background_approach import BackgroundApproachPlanner

    starts: list[float] = []

    def solve(
        anchor: str,
        start: RobotConfiguration,
        ratio: float,
    ) -> RouteStub:
        starts.append(float(start.q_sdk[0]))
        return RouteStub(anchor, ratio, _configuration(ratio))

    planner = BackgroundApproachPlanner(solve, coarse_step=0.25)
    try:
        planner.rebuild(
            "captured",
            initial_configuration=_configuration(0.0),
            requested_ratio=1.0,
        )
        snapshot = _wait_for(
            lambda: (
                value
                if not (value := planner.snapshot()).planning
                else None
            )
        )

        assert starts == [0.0, 0.25, 0.5, 0.75]
        assert snapshot.safe_max_ratio == 1.0
        assert snapshot.trajectory is not None
        assert [segment.start_ratio for segment in snapshot.trajectory.segments] == [
            0.0,
            0.25,
            0.5,
            0.75,
        ]
        np.testing.assert_allclose(
            snapshot.trajectory.sample(0.625).q_sdk,
            _configuration(0.625).q_sdk,
        )
    finally:
        planner.close()


def test_detour_sampling_uses_waypoint_without_running_solver() -> None:
    """The command-side sample path includes the certified detour and no IK."""

    from igris_pyroki.background_approach import BackgroundApproachPlanner

    solve_count = 0

    def solve(
        anchor: str,
        start: RobotConfiguration,
        ratio: float,
    ) -> RouteStub:
        nonlocal solve_count
        solve_count += 1
        return RouteStub(
            anchor,
            ratio,
            _configuration(2.0),
            waypoint_configuration=_configuration(1.0),
            mode="detour",
        )

    planner = BackgroundApproachPlanner(solve, coarse_step=1.0)
    try:
        planner.rebuild(
            "captured",
            initial_configuration=_configuration(0.0),
            requested_ratio=1.0,
        )
        snapshot = _wait_for(
            lambda: (
                value
                if not (value := planner.snapshot()).planning
                else None
            )
        )
        assert snapshot.trajectory is not None
        count_after_planning = solve_count

        np.testing.assert_allclose(
            snapshot.trajectory.sample(0.5).q_sdk,
            _configuration(1.0).q_sdk,
        )
        np.testing.assert_allclose(
            snapshot.trajectory.sample(0.75).q_sdk,
            _configuration(1.5).q_sdk,
        )
        assert solve_count == count_after_planning
    finally:
        planner.close()


def test_blocked_segment_ends_the_certified_contiguous_horizon() -> None:
    """No successful point beyond a blocked adjacent segment is advertised."""

    from igris_pyroki.background_approach import BackgroundApproachPlanner

    attempted: list[float] = []

    def solve(
        anchor: str,
        start: RobotConfiguration,
        ratio: float,
    ) -> RouteStub:
        attempted.append(ratio)
        return RouteStub(
            anchor,
            ratio,
            _configuration(ratio),
            mode="blocked" if ratio >= 0.75 else "direct",
        )

    planner = BackgroundApproachPlanner(solve, coarse_step=0.25)
    try:
        planner.rebuild(
            "captured",
            initial_configuration=_configuration(0.0),
            requested_ratio=1.0,
        )
        snapshot = _wait_for(
            lambda: (
                value
                if not (value := planner.snapshot()).planning
                else None
            )
        )

        assert attempted == [0.25, 0.5, 0.75]
        assert snapshot.safe_max_ratio == 0.5
        assert snapshot.blocked_ratio == 0.75
        assert snapshot.previewed_ratio == 0.5
        assert snapshot.trajectory is not None
        assert len(snapshot.trajectory.segments) == 2
    finally:
        planner.close()


def test_request_is_non_blocking_and_old_generation_cannot_publish() -> None:
    """A slow old solve must not overwrite a newer measured-state trajectory."""

    from igris_pyroki.background_approach import BackgroundApproachPlanner

    old_started = threading.Event()
    release_old = threading.Event()

    def solve(
        anchor: str,
        start: RobotConfiguration,
        ratio: float,
    ) -> RouteStub:
        if anchor == "old":
            old_started.set()
            release_old.wait(timeout=1.0)
        return RouteStub(anchor, ratio, _configuration(ratio))

    planner = BackgroundApproachPlanner(solve, coarse_step=0.25)
    try:
        first_generation = planner.rebuild(
            "old",
            initial_configuration=_configuration(0.0),
            requested_ratio=0.6,
        )
        assert old_started.wait(timeout=1.0)

        started = time.perf_counter()
        planner.request(0.8)
        assert time.perf_counter() - started < 0.05

        second_generation = planner.rebuild(
            "new",
            initial_configuration=_configuration(0.0),
            requested_ratio=0.8,
        )
        assert second_generation == first_generation + 1
        release_old.set()

        snapshot = _wait_for(
            lambda: (
                value
                if (value := planner.snapshot()).safe_max_ratio == 1.0
                else None
            )
        )
        assert snapshot.generation == second_generation
        assert snapshot.trajectory is not None
        assert all(
            segment.route.anchor == "new"
            for segment in snapshot.trajectory.segments
        )
    finally:
        release_old.set()
        planner.close()


def test_planner_precomputes_twenty_percent_ahead_without_limiting_full_range() -> None:
    """A 20% lookahead must not turn the full approach into a 20% slider."""

    from igris_pyroki.background_approach import BackgroundApproachPlanner

    attempted: list[float] = []

    def solve(
        anchor: str,
        start: RobotConfiguration,
        ratio: float,
    ) -> RouteStub:
        attempted.append(ratio)
        return RouteStub(anchor, ratio, _configuration(ratio))

    planner = BackgroundApproachPlanner(
        solve,
        coarse_step=0.05,
        lookahead_ratio=0.20,
        planning_deadline_s=2.0,
    )
    try:
        planner.rebuild(
            "captured",
            initial_configuration=_configuration(0.0),
            requested_ratio=0.0,
        )
        initial = _wait_for(
            lambda: (
                value
                if not (value := planner.snapshot()).planning
                else None
            )
        )

        assert attempted == [0.05, 0.1, 0.15, 0.2]
        assert initial.safe_max_ratio == 0.2
        assert initial.full_range_max_ratio == 1.0
        assert initial.lookahead_ratio == 0.2
        assert initial.previewed_ratio == 0.0

        planner.request(0.2)
        extended = _wait_for(
            lambda: (
                value
                if not (value := planner.snapshot()).planning
                else None
            )
        )

        assert attempted == [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
        assert extended.safe_max_ratio == 0.4
        assert extended.previewed_ratio == 0.2
        assert not extended.deadline_exceeded
    finally:
        planner.close()


def test_planning_deadline_keeps_only_completed_contiguous_prefix() -> None:
    """A slow planner stops extending instead of delaying indefinitely."""

    from igris_pyroki.background_approach import BackgroundApproachPlanner

    now = [10.0]
    attempted: list[float] = []

    def solve(
        anchor: str,
        start: RobotConfiguration,
        ratio: float,
    ) -> RouteStub:
        attempted.append(ratio)
        now[0] += 2.1
        return RouteStub(anchor, ratio, _configuration(ratio))

    planner = BackgroundApproachPlanner(
        solve,
        coarse_step=0.1,
        lookahead_ratio=0.3,
        planning_deadline_s=2.0,
        clock=lambda: now[0],
    )
    try:
        planner.rebuild(
            "captured",
            initial_configuration=_configuration(0.0),
            requested_ratio=0.3,
        )
        snapshot = _wait_for(
            lambda: (
                value
                if not (value := planner.snapshot()).planning
                else None
            )
        )

        assert attempted == [0.1]
        assert snapshot.safe_max_ratio == 0.1
        assert snapshot.deadline_exceeded
        assert abs(snapshot.planning_elapsed_s - 2.1) < 1.0e-12
    finally:
        planner.close()
