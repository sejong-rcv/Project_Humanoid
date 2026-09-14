from __future__ import annotations

import threading

import numpy as np
import pytest


def test_hold_frame_preserves_non_arm_joints_and_overlays_only_both_arms() -> None:
    from igris_pyroki.mujoco_lowcmd import build_mujoco_hold_frame

    measured = np.linspace(-0.30, 0.30, 31)
    arm_target = np.linspace(-0.70, 0.70, 14)

    frame = build_mujoco_hold_frame(measured, arm_target=arm_target)

    np.testing.assert_array_equal(frame.q[:15], measured[:15])
    np.testing.assert_array_equal(frame.q[15:29], arm_target)
    np.testing.assert_array_equal(frame.q[29:], measured[29:])
    np.testing.assert_array_equal(frame.dq, np.zeros(31))
    np.testing.assert_array_equal(frame.tau, np.zeros(31))
    np.testing.assert_array_equal(
        frame.kp,
        np.array(
            [
                60.757285, 100.0, 100.0, 118.435253, 122.136354,
                60.757285, 118.435253, 55.0, 55.0, 118.435253,
                122.136354, 60.757285, 118.435253, 55.0, 55.0,
                60.757285, 60.757285, 60.757285, 60.757285, 30.0,
                30.0, 30.0, 60.757285, 60.757285, 60.757285,
                60.757285, 30.0, 30.0, 30.0, 0.0, 0.0,
            ],
            dtype=np.float64,
        ),
    )
    np.testing.assert_array_equal(
        frame.kd,
        np.array(
            [
                4.297699, 5.5, 5.5, 15.079645, 10.367256, 4.297699,
                15.079645, 9.0, 9.0, 15.079645, 10.367256, 4.297699,
                15.079645, 9.0, 9.0, 4.297699, 4.297699, 4.297699,
                4.297699, 3.0, 3.0, 3.0, 4.297699, 4.297699,
                4.297699, 4.297699, 3.0, 3.0, 3.0, 0.0, 0.0,
            ],
            dtype=np.float64,
        ),
    )


class _Field:
    def __init__(self, value=0) -> None:
        self.value = value

    def __call__(self, *args):
        if args:
            self.value = args[0]
        return self.value


class _Motor:
    def __init__(self) -> None:
        self.id = _Field()
        self.q = _Field()
        self.dq = _Field()
        self.tau = _Field()
        self.kp = _Field()
        self.kd = _Field()


class _Header:
    def __init__(self) -> None:
        self.seq = _Field()
        self.sec = _Field()
        self.nanosec = _Field()


class _LowCmd:
    def __init__(self) -> None:
        self._header = _Header()
        self._modes = []
        self._motors = [_Motor() for _ in range(31)]

    def header(self):
        return self._header

    def kinematic_modes(self, values=None):
        if values is not None:
            self._modes = list(values)
        return self._modes

    def motors(self):
        return self._motors


class _Sdk:
    class KinematicMode:
        PJS = 1

    LowCmd = _LowCmd


class _Publisher:
    def __init__(self, stop: threading.Event) -> None:
        self.stop = stop
        self.records = []

    def write(self, message) -> None:
        self.records.append(
            (
                message.header().seq(),
                message.header().sec(),
                message.header().nanosec(),
                tuple(message.kinematic_modes()),
                tuple(
                    (
                        motor.id(), motor.q(), motor.dq(), motor.tau(),
                        motor.kp(), motor.kd(),
                    )
                    for motor in message.motors()
                ),
            )
        )
        if len(self.records) == 3:
            self.stop.set()


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.now += duration


def test_stream_emits_complete_pjs_lowcmd_with_monotonic_headers() -> None:
    from igris_pyroki.mujoco_lowcmd import (
        build_mujoco_hold_frame,
        run_mujoco_lowcmd_stream,
    )

    frame = build_mujoco_hold_frame(np.arange(31, dtype=np.float64) / 10.0)
    stop = threading.Event()
    publisher = _Publisher(stop)
    clock = _Clock()

    stats = run_mujoco_lowcmd_stream(
        publisher,
        _Sdk,
        lambda: frame,
        stop,
        rate_hz=100.0,
        clock=clock,
        sleep=clock.sleep,
        wall_time_ns=lambda: 1_500_000_010,
    )

    assert [record[0] for record in publisher.records] == [0, 1, 2]
    assert publisher.records[0][1:4] == (
        1,
        500_000_010,
        (1, 1, 1, 1, 1),
    )
    first_motor = publisher.records[0][4][0]
    last_motor = publisher.records[0][4][-1]
    assert first_motor == (0, 0.0, 0.0, 0.0, 60.757285, 4.297699)
    assert last_motor == (30, 3.0, 0.0, 0.0, 0.0, 0.0)
    assert stats.publish_count == 3
    assert stats.deadline_miss_count == 0


def test_stream_reports_a_deadline_miss_before_the_stream_stops() -> None:
    """Catches hiding stream deadline misses until after motion completion."""

    from igris_pyroki.mujoco_lowcmd import (
        build_mujoco_hold_frame,
        run_mujoco_lowcmd_stream,
    )

    class LateClock(_Clock):
        def sleep(self, duration: float) -> None:
            self.now += duration + 0.02

    frame = build_mujoco_hold_frame(np.zeros(31))
    stop = threading.Event()
    publisher = _Publisher(stop)
    clock = LateClock()
    observed = []

    run_mujoco_lowcmd_stream(
        publisher,
        _Sdk,
        lambda: frame,
        stop,
        rate_hz=100.0,
        clock=clock,
        sleep=clock.sleep,
        wall_time_ns=lambda: 0,
        progress_callback=observed.append,
    )

    assert observed[0].deadline_miss_count == 0
    assert observed[1].deadline_miss_count == 1


def test_arm_blend_uses_quintic_progress_without_moving_other_joints() -> None:
    from igris_pyroki.mujoco_lowcmd import blend_mujoco_arm_frame

    measured = np.linspace(-0.30, 0.30, 31)
    start_arm = np.linspace(-0.20, 0.20, 14)
    target_arm = np.linspace(-0.80, 0.80, 14)

    start = blend_mujoco_arm_frame(
        measured, start_arm, target_arm, progress=0.0
    )
    middle = blend_mujoco_arm_frame(
        measured, start_arm, target_arm, progress=0.5
    )
    end = blend_mujoco_arm_frame(
        measured, start_arm, target_arm, progress=1.0
    )

    np.testing.assert_array_equal(start.q[15:29], start_arm)
    np.testing.assert_allclose(
        middle.q[15:29], start_arm + 0.5 * (target_arm - start_arm)
    )
    np.testing.assert_array_equal(end.q[15:29], target_arm)
    for frame in (start, middle, end):
        np.testing.assert_array_equal(frame.q[:15], measured[:15])
        np.testing.assert_array_equal(frame.q[29:], measured[29:])


def test_resolve_arm_target_supports_single_joint_probe_and_absolute_target() -> None:
    from igris_pyroki.mujoco_lowcmd import resolve_mujoco_arm_target

    start = np.linspace(-0.3, 0.3, 14)

    single = resolve_mujoco_arm_target(start, joint_index=15, delta_rad=0.02)
    expected = np.array(start, copy=True)
    expected[0] += 0.02
    np.testing.assert_allclose(single, expected)

    absolute = np.linspace(-0.7, 0.7, 14)
    np.testing.assert_array_equal(
        resolve_mujoco_arm_target(start, arm_target=absolute), absolute
    )


def test_sample_arm_plan_blends_contiguous_stages_without_mode_gaps() -> None:
    from igris_pyroki.mujoco_lowcmd import sample_mujoco_arm_plan

    start = np.zeros(14)
    first = np.ones(14)
    second = np.full(14, 3.0)

    np.testing.assert_array_equal(
        sample_mujoco_arm_plan(start, [first, second], elapsed_s=0.0, blend_seconds=2.0),
        start,
    )
    np.testing.assert_array_equal(
        sample_mujoco_arm_plan(start, [first, second], elapsed_s=2.0, blend_seconds=2.0),
        first,
    )
    np.testing.assert_allclose(
        sample_mujoco_arm_plan(start, [first, second], elapsed_s=3.0, blend_seconds=2.0),
        np.full(14, 2.0),
    )
    np.testing.assert_array_equal(
        sample_mujoco_arm_plan(start, [first, second], elapsed_s=8.0, blend_seconds=2.0),
        second,
    )


def test_sample_arm_plan_holds_each_endpoint_before_the_next_stage() -> None:
    """Catches starting the next stage before the tracking guard can settle."""

    from igris_pyroki.mujoco_lowcmd import sample_mujoco_arm_plan

    start = np.zeros(14)
    first = np.ones(14)
    second = np.full(14, 3.0)

    for elapsed in (2.0, 2.5, 3.0):
        np.testing.assert_array_equal(
            sample_mujoco_arm_plan(
                start, [first, second], elapsed_s=elapsed,
                blend_seconds=2.0, hold_seconds=1.0,
            ),
            first,
        )
    np.testing.assert_allclose(
        sample_mujoco_arm_plan(
            start, [first, second], elapsed_s=4.0,
            blend_seconds=2.0, hold_seconds=1.0,
        ),
        np.full(14, 2.0),
    )


def test_palm_stage_specs_keep_twist_after_approach_in_same_lineage() -> None:
    """Catches sending twist without first establishing the approach solution."""

    from igris_pyroki.mujoco_lowcmd import build_mujoco_palm_stage_specs

    stages = build_mujoco_palm_stage_specs(
        approach_max_m=0.5,
        approach_ratio=0.2,
        twist_angle_rad=np.deg2rad(10.0),
        minimum_gap_m=0.1,
    )

    assert [stage.name for stage in stages] == ["facing", "approach", "twist"]
    assert [stage.mode for stage in stages] == [
        "PALM_FACING",
        "PALM_APPROACH",
        "PALM_TWIST",
    ]
    assert stages[1].approach_gap_m == 0.42
    assert stages[2].approach_gap_m == 0.42
    assert stages[2].twist_angle_rad == np.deg2rad(10.0)


def test_aggressive_sweep_pairs_both_twist_directions_at_each_depth() -> None:
    """Catches omitting a sign or mixing approach depth between paired cases."""

    from igris_pyroki.mujoco_lowcmd import build_mujoco_palm_sweep_specs

    cases = build_mujoco_palm_sweep_specs(
        approach_ratios=(0.2, 0.5),
        twist_angles_rad=(np.deg2rad(15.0), np.deg2rad(30.0)),
    )

    assert [case.name for case in cases] == [
        "approach_20_twist_pos_15",
        "approach_20_twist_neg_15",
        "approach_20_twist_pos_30",
        "approach_20_twist_neg_30",
        "approach_50_twist_pos_15",
        "approach_50_twist_neg_15",
        "approach_50_twist_pos_30",
        "approach_50_twist_neg_30",
    ]
    np.testing.assert_allclose(
        [case.twist_angle_rad for case in cases],
        np.deg2rad([15.0, -15.0, 30.0, -30.0, 15.0, -15.0, 30.0, -30.0]),
    )
    assert [case.approach_ratio for case in cases] == [
        0.2, 0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5,
    ]


def test_aggressive_cycle_returns_through_zero_without_leaving_low_walk() -> None:
    """Catches discontinuous +angle to -angle jumps or missing repeat stages."""

    from igris_pyroki.mujoco_lowcmd import build_mujoco_palm_cycle_specs

    stages = build_mujoco_palm_cycle_specs(
        approach_max_m=0.5,
        approach_ratio=0.5,
        twist_angle_rad=np.deg2rad(45.0),
        minimum_gap_m=0.1,
        cycles=2,
    )

    assert [stage.name for stage in stages] == [
        "facing",
        "approach",
        "twist_pos_1",
        "twist_zero_after_pos_1",
        "twist_neg_1",
        "twist_zero_after_neg_1",
        "twist_pos_2",
        "twist_zero_after_pos_2",
        "twist_neg_2",
        "twist_zero_after_neg_2",
    ]
    assert [stage.mode for stage in stages] == [
        "PALM_FACING",
        "PALM_APPROACH",
        "PALM_TWIST",
        "PALM_TWIST",
        "PALM_TWIST",
        "PALM_TWIST",
        "PALM_TWIST",
        "PALM_TWIST",
        "PALM_TWIST",
        "PALM_TWIST",
    ]
    np.testing.assert_allclose(
        [stage.twist_angle_rad for stage in stages],
        np.deg2rad([0.0, 0.0, 45.0, 0.0, -45.0, 0.0, 45.0, 0.0, -45.0, 0.0]),
    )
    assert all(stage.approach_gap_m == 0.3 for stage in stages[1:])


def test_aggressive_selection_requires_contiguous_clear_symmetric_pairs() -> None:
    """Catches selecting a one-sided result or jumping beyond a failed angle."""

    from igris_pyroki.mujoco_lowcmd import (
        MujocoPalmSweepResult,
        MujocoPalmSweepSpec,
        select_aggressive_symmetric_case,
    )

    def result(ratio, degrees, valid=True, clearance=0.02):
        sign = "pos" if degrees > 0 else "neg"
        spec = MujocoPalmSweepSpec(
            f"approach_{round(100 * ratio)}_twist_{sign}_{abs(degrees)}",
            ratio,
            np.deg2rad(degrees),
        )
        return MujocoPalmSweepResult(spec, valid, valid, clearance)

    results = [
        result(0.2, 15), result(0.2, -15),
        result(0.2, 30), result(0.2, -30),
        result(0.8, 15), result(0.8, -15),
        result(0.8, 30), result(0.8, -30, valid=False),
        result(0.8, 45), result(0.8, -45),
    ]

    selected = select_aggressive_symmetric_case(
        results,
        collision_margin_m=0.005,
    )

    assert selected.approach_ratio == 0.2
    assert selected.twist_angle_rad == np.deg2rad(30.0)


def test_elbow_seed_selection_prefers_most_flexed_collision_clear_route() -> None:
    """Catches selecting an aggressive seed that violates the clearance gate."""

    from igris_pyroki.mujoco_lowcmd import (
        MujocoElbowRouteResult,
        select_aggressive_elbow_route,
    )

    candidates = [
        MujocoElbowRouteResult(-60.0, True, True, 0.010, 1.4),
        MujocoElbowRouteResult(-75.0, True, True, 0.007, 1.7),
        MujocoElbowRouteResult(-90.0, True, True, 0.004, 2.0),
    ]

    selected = select_aggressive_elbow_route(
        candidates,
        collision_margin_m=0.005,
    )

    assert selected.elbow_seed_deg == -75.0


def test_elbow_seed_selection_rejects_when_no_route_meets_margin() -> None:
    from igris_pyroki.mujoco_lowcmd import (
        MujocoElbowRouteResult,
        select_aggressive_elbow_route,
    )

    candidates = [
        MujocoElbowRouteResult(-75.0, False, False, -0.001, 1.7),
        MujocoElbowRouteResult(-90.0, True, True, 0.004, 2.0),
    ]

    with pytest.raises(ValueError, match="no collision-clear elbow route"):
        select_aggressive_elbow_route(candidates, collision_margin_m=0.005)


def test_execution_guard_checks_stream_state_and_stage_boundary_tracking() -> None:
    """Catches continuing after a missed frame, stale state, or bad stage tracking."""

    from igris_pyroki.mujoco_lowcmd import evaluate_mujoco_execution_guard

    measured = np.zeros(14)
    target = np.zeros(14)
    assert evaluate_mujoco_execution_guard(
        measured, target, check_tracking=False,
        lowstate_age_s=0.01, deadline_miss_count=0,
    ) is None
    assert evaluate_mujoco_execution_guard(
        measured, target, check_tracking=False,
        lowstate_age_s=0.01, deadline_miss_count=1,
    ) == "stream_deadline_miss"
    assert evaluate_mujoco_execution_guard(
        measured, target, check_tracking=False,
        lowstate_age_s=0.30, deadline_miss_count=0,
    ) == "lowstate_stale"
    target[3] = 0.051
    assert evaluate_mujoco_execution_guard(
        measured, target, check_tracking=True,
        lowstate_age_s=0.01, deadline_miss_count=0,
    ) == "arm_tracking_error"
    assert evaluate_mujoco_execution_guard(
        measured, target, check_tracking=False,
        lowstate_age_s=0.01, deadline_miss_count=0,
    ) is None


def test_stage_guard_waits_for_endpoint_settle_before_checking_tracking() -> None:
    """Catches sampling physical tracking at the exact command endpoint."""

    from igris_pyroki.mujoco_lowcmd import next_mujoco_guard_stage_index

    assert next_mujoco_guard_stage_index(
        elapsed_s=3.00, blend_seconds=3.0, settle_seconds=0.25,
        checked_stages=0, stage_count=4,
    ) is None
    assert next_mujoco_guard_stage_index(
        elapsed_s=3.25, blend_seconds=3.0, settle_seconds=0.25,
        checked_stages=0, stage_count=4,
    ) == 0
    assert next_mujoco_guard_stage_index(
        elapsed_s=6.24, blend_seconds=3.0, settle_seconds=0.25,
        checked_stages=1, stage_count=4,
    ) is None
    assert next_mujoco_guard_stage_index(
        elapsed_s=6.25, blend_seconds=3.0, settle_seconds=0.25,
        hold_seconds=0.0, checked_stages=1, stage_count=4,
    ) == 1
    assert next_mujoco_guard_stage_index(
        elapsed_s=6.25, blend_seconds=3.0, settle_seconds=0.25,
        hold_seconds=0.5, checked_stages=1, stage_count=4,
    ) is None
    assert next_mujoco_guard_stage_index(
        elapsed_s=6.75, blend_seconds=3.0, settle_seconds=0.25,
        hold_seconds=0.5, checked_stages=1, stage_count=4,
    ) == 1
