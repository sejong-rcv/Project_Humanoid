"""MuJoCo-only LowCmd helpers for the supplied IGRIS-C simulator."""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Callable
from dataclasses import dataclass
import math
import threading
import time
from typing import Any

import numpy as np

from igris_pyroki.robot.types import CommandFrame


ARM_SLICE = slice(15, 29)

MUJOCO_HOLD_KP = np.asarray(
    [
        60.757285, 100.0, 100.0, 118.435253, 122.136354, 60.757285,
        118.435253, 55.0, 55.0, 118.435253, 122.136354, 60.757285,
        118.435253, 55.0, 55.0, 60.757285, 60.757285, 60.757285,
        60.757285, 30.0, 30.0, 30.0, 60.757285, 60.757285, 60.757285,
        60.757285, 30.0, 30.0, 30.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)
MUJOCO_HOLD_KD = np.asarray(
    [
        4.297699, 5.5, 5.5, 15.079645, 10.367256, 4.297699,
        15.079645, 9.0, 9.0, 15.079645, 10.367256, 4.297699,
        15.079645, 9.0, 9.0, 4.297699, 4.297699, 4.297699, 4.297699,
        3.0, 3.0, 3.0, 4.297699, 4.297699, 4.297699, 4.297699,
        3.0, 3.0, 3.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class MujocoStreamStats:
    publish_count: int
    deadline_miss_count: int
    max_lateness_s: float


@dataclass(frozen=True)
class MujocoPalmStageSpec:
    name: str
    mode: str
    approach_gap_m: float
    twist_angle_rad: float


@dataclass(frozen=True)
class MujocoPalmSweepSpec:
    name: str
    approach_ratio: float
    twist_angle_rad: float


@dataclass(frozen=True)
class MujocoPalmSweepResult:
    spec: MujocoPalmSweepSpec
    valid: bool
    collision_free: bool
    min_collision_distance_m: float


@dataclass(frozen=True)
class MujocoPalmCampaignSelection:
    approach_ratio: float
    twist_angle_rad: float


@dataclass(frozen=True)
class MujocoElbowRouteResult:
    elbow_seed_deg: float
    valid: bool
    collision_free: bool
    min_collision_distance_m: float
    total_arm_motion_rad: float


def evaluate_mujoco_execution_guard(
    measured_arm: Sequence[float],
    target_arm: Sequence[float],
    *,
    check_tracking: bool,
    lowstate_age_s: float,
    deadline_miss_count: int,
    max_tracking_error_rad: float = 0.05,
    lowstate_timeout_s: float = 0.25,
) -> str | None:
    """Return the first reason that must stop a simulator-only campaign."""

    measured = np.asarray(measured_arm, dtype=np.float64)
    target = np.asarray(target_arm, dtype=np.float64)
    if measured.shape != (14,) or target.shape != (14,):
        raise ValueError("measured_arm and target_arm must contain 14 values")
    if not np.isfinite(measured).all() or not np.isfinite(target).all():
        raise ValueError("measured_arm and target_arm must be finite")
    age = float(lowstate_age_s)
    error_limit = float(max_tracking_error_rad)
    state_timeout = float(lowstate_timeout_s)
    if not math.isfinite(age) or age < 0.0:
        raise ValueError("lowstate_age_s must be finite and non-negative")
    if not math.isfinite(error_limit) or error_limit <= 0.0:
        raise ValueError("max_tracking_error_rad must be finite and positive")
    if not math.isfinite(state_timeout) or state_timeout <= 0.0:
        raise ValueError("lowstate_timeout_s must be finite and positive")
    if isinstance(deadline_miss_count, bool) or deadline_miss_count < 0:
        raise ValueError("deadline_miss_count must be a non-negative integer")
    if deadline_miss_count:
        return "stream_deadline_miss"
    if age > state_timeout:
        return "lowstate_stale"
    if check_tracking and float(np.max(np.abs(measured - target))) > error_limit:
        return "arm_tracking_error"
    return None


def next_mujoco_guard_stage_index(
    *,
    elapsed_s: float,
    blend_seconds: float,
    settle_seconds: float,
    hold_seconds: float = 0.0,
    checked_stages: int,
    stage_count: int,
) -> int | None:
    """Return the next endpoint whose settling interval has elapsed."""

    elapsed = float(elapsed_s)
    blend = float(blend_seconds)
    settle = float(settle_seconds)
    hold = float(hold_seconds)
    if not all(math.isfinite(value) for value in (elapsed, blend, settle, hold)):
        raise ValueError("guard timing values must be finite")
    if elapsed < 0.0 or blend <= 0.0 or settle < 0.0 or hold < 0.0:
        raise ValueError("guard timing values are outside their valid range")
    if (
        isinstance(checked_stages, bool)
        or isinstance(stage_count, bool)
        or checked_stages < 0
        or stage_count <= 0
        or checked_stages > stage_count
    ):
        raise ValueError("guard stage counts are invalid")
    if checked_stages == stage_count:
        return None
    check_at = checked_stages * (blend + hold) + blend + settle
    return checked_stages if elapsed >= check_at else None


def select_aggressive_symmetric_case(
    results: Sequence[MujocoPalmSweepResult],
    *,
    collision_margin_m: float,
) -> MujocoPalmCampaignSelection:
    """Select the largest contiguous symmetric angle, then deepest approach."""

    margin = float(collision_margin_m)
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("collision_margin_m must be finite and non-negative")
    grouped: dict[float, dict[float, dict[int, MujocoPalmSweepResult]]] = {}
    for result in results:
        if not isinstance(result, MujocoPalmSweepResult):
            raise ValueError("results must contain MujocoPalmSweepResult values")
        ratio = result.spec.approach_ratio
        angle = result.spec.twist_angle_rad
        sign = 1 if angle > 0.0 else -1
        grouped.setdefault(ratio, {}).setdefault(abs(angle), {})[sign] = result

    candidates = []
    for ratio, by_angle in grouped.items():
        last_clear = None
        for angle in sorted(by_angle):
            pair = by_angle[angle]
            if set(pair) != {-1, 1}:
                break
            if not all(
                item.valid
                and item.collision_free
                and item.min_collision_distance_m >= margin
                for item in pair.values()
            ):
                break
            last_clear = angle
        if last_clear is not None:
            candidates.append((last_clear, ratio))
    if not candidates:
        raise ValueError("no contiguous collision-clear symmetric twist pair")
    angle, ratio = max(candidates)
    return MujocoPalmCampaignSelection(ratio, angle)


def select_aggressive_elbow_route(
    results: Sequence[MujocoElbowRouteResult],
    *,
    collision_margin_m: float,
) -> MujocoElbowRouteResult:
    """Select the most-flexed seed whose complete route clears the margin."""

    margin = float(collision_margin_m)
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("collision_margin_m must be finite and non-negative")
    candidates = []
    for result in results:
        if not isinstance(result, MujocoElbowRouteResult):
            raise ValueError("results must contain MujocoElbowRouteResult values")
        values = (
            result.elbow_seed_deg,
            result.min_collision_distance_m,
            result.total_arm_motion_rad,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("elbow route metrics must be finite")
        if (
            result.valid
            and result.collision_free
            and result.min_collision_distance_m >= margin
        ):
            candidates.append(result)
    if not candidates:
        raise ValueError("no collision-clear elbow route")
    return min(
        candidates,
        key=lambda item: (
            item.elbow_seed_deg,
            item.total_arm_motion_rad,
        ),
    )


def build_mujoco_palm_sweep_specs(
    *,
    approach_ratios: Sequence[float],
    twist_angles_rad: Sequence[float],
) -> tuple[MujocoPalmSweepSpec, ...]:
    """Pair positive and negative twist candidates at every approach depth."""

    ratios = tuple(float(value) for value in approach_ratios)
    angles = tuple(float(value) for value in twist_angles_rad)
    if not ratios or not angles:
        raise ValueError("approach ratios and twist angles must not be empty")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in ratios):
        raise ValueError("approach ratios must be finite and within [0, 1]")
    if any(not math.isfinite(value) or value <= 0.0 for value in angles):
        raise ValueError("twist angles must be finite and positive")

    cases = []
    for ratio in ratios:
        ratio_percent = round(100.0 * ratio)
        for angle in angles:
            angle_degrees = round(math.degrees(angle))
            for sign, label in ((1.0, "pos"), (-1.0, "neg")):
                cases.append(
                    MujocoPalmSweepSpec(
                        f"approach_{ratio_percent}_twist_{label}_{angle_degrees}",
                        ratio,
                        sign * angle,
                    )
                )
    return tuple(cases)


def build_mujoco_palm_stage_specs(
    *,
    approach_max_m: float,
    approach_ratio: float,
    twist_angle_rad: float,
    minimum_gap_m: float,
) -> tuple[MujocoPalmStageSpec, ...]:
    """Describe an ordered facing/approach/twist worker request lineage."""

    maximum = float(approach_max_m)
    minimum = float(minimum_gap_m)
    ratio = float(approach_ratio)
    twist = float(twist_angle_rad)
    if not all(math.isfinite(value) for value in (maximum, minimum, ratio, twist)):
        raise ValueError("palm stage inputs must be finite")
    if minimum < 0.0 or maximum < minimum:
        raise ValueError("palm gap bounds are invalid")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("approach_ratio must be within [0, 1]")
    gap = maximum - ratio * (maximum - minimum)
    stages = [MujocoPalmStageSpec("facing", "PALM_FACING", minimum, 0.0)]
    if ratio > 0.0:
        stages.append(MujocoPalmStageSpec("approach", "PALM_APPROACH", gap, 0.0))
    if twist != 0.0:
        if ratio <= 0.0:
            raise ValueError("nonzero twist requires an approach stage")
        stages.append(MujocoPalmStageSpec("twist", "PALM_TWIST", gap, twist))
    return tuple(stages)


def build_mujoco_palm_cycle_specs(
    *,
    approach_max_m: float,
    approach_ratio: float,
    twist_angle_rad: float,
    minimum_gap_m: float,
    cycles: int,
) -> tuple[MujocoPalmStageSpec, ...]:
    """Build facing/approach followed by symmetric twist-return cycles."""

    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles <= 0:
        raise ValueError("cycles must be a positive integer")
    angle = float(twist_angle_rad)
    if not math.isfinite(angle) or angle <= 0.0:
        raise ValueError("twist_angle_rad must be finite and positive")
    stages = list(
        build_mujoco_palm_stage_specs(
            approach_max_m=approach_max_m,
            approach_ratio=approach_ratio,
            twist_angle_rad=0.0,
            minimum_gap_m=minimum_gap_m,
        )
    )
    if approach_ratio <= 0.0:
        raise ValueError("twist cycles require a nonzero approach ratio")
    gap = stages[-1].approach_gap_m
    for cycle in range(1, cycles + 1):
        stages.extend(
            (
                MujocoPalmStageSpec(f"twist_pos_{cycle}", "PALM_TWIST", gap, angle),
                MujocoPalmStageSpec(
                    f"twist_zero_after_pos_{cycle}", "PALM_TWIST", gap, 0.0
                ),
                MujocoPalmStageSpec(f"twist_neg_{cycle}", "PALM_TWIST", gap, -angle),
                MujocoPalmStageSpec(
                    f"twist_zero_after_neg_{cycle}", "PALM_TWIST", gap, 0.0
                ),
            )
        )
    return tuple(stages)


def resolve_mujoco_arm_target(
    start_arm: Sequence[float],
    *,
    joint_index: int | None = None,
    delta_rad: float = 0.0,
    arm_target: Sequence[float] | None = None,
) -> np.ndarray:
    """Resolve either a small single-joint probe or an absolute 14-DoF target."""

    start = np.asarray(start_arm, dtype=np.float64)
    if start.shape != (14,) or not np.isfinite(start).all():
        raise ValueError("start_arm must contain 14 finite values")
    if arm_target is not None:
        if joint_index is not None:
            raise ValueError("joint_index and arm_target are mutually exclusive")
        target = np.asarray(arm_target, dtype=np.float64)
        if target.shape != (14,) or not np.isfinite(target).all():
            raise ValueError("arm_target must contain 14 finite values")
        return np.array(target, copy=True)
    if joint_index not in range(ARM_SLICE.start, ARM_SLICE.stop):
        raise ValueError("joint_index must select one of the 14 arm joints (15..28)")
    delta = float(delta_rad)
    if not math.isfinite(delta):
        raise ValueError("delta_rad must be finite")
    target = np.array(start, copy=True)
    target[joint_index - ARM_SLICE.start] += delta
    return target


def sample_mujoco_arm_plan(
    start_arm: Sequence[float],
    stage_targets: Sequence[Sequence[float]],
    *,
    elapsed_s: float,
    blend_seconds: float,
    hold_seconds: float = 0.0,
) -> np.ndarray:
    """Sample contiguous quintic arm stages for one uninterrupted LowCmd stream."""

    start = np.asarray(start_arm, dtype=np.float64)
    if start.shape != (14,) or not np.isfinite(start).all():
        raise ValueError("start_arm must contain 14 finite values")
    targets = [np.asarray(target, dtype=np.float64) for target in stage_targets]
    if not targets:
        raise ValueError("stage_targets must not be empty")
    if any(target.shape != (14,) or not np.isfinite(target).all() for target in targets):
        raise ValueError("each stage target must contain 14 finite values")
    duration = float(blend_seconds)
    hold = float(hold_seconds)
    elapsed = float(elapsed_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("blend_seconds must be finite and positive")
    if not math.isfinite(hold) or hold < 0.0:
        raise ValueError("hold_seconds must be finite and non-negative")
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ValueError("elapsed_s must be finite and non-negative")
    stage_period = duration + hold
    stage_index = min(int(elapsed // stage_period), len(targets) - 1)
    stage_start = start if stage_index == 0 else targets[stage_index - 1]
    phase = min(
        1.0,
        max(0.0, (elapsed - stage_index * stage_period) / duration),
    )
    amount = 6.0 * phase**5 - 15.0 * phase**4 + 10.0 * phase**3
    return np.asarray(stage_start + amount * (targets[stage_index] - stage_start))


def build_mujoco_hold_frame(
    measured_q: Sequence[float],
    *,
    arm_target: Sequence[float] | None = None,
) -> CommandFrame:
    """Freeze a measured simulator pose and optionally replace both arms."""

    q = np.asarray(measured_q, dtype=np.float64)
    if q.shape != (31,) or not np.isfinite(q).all():
        raise ValueError("measured_q must contain 31 finite values")
    target = np.array(q, copy=True)
    if arm_target is not None:
        arms = np.asarray(arm_target, dtype=np.float64)
        if arms.shape != (14,) or not np.isfinite(arms).all():
            raise ValueError("arm_target must contain 14 finite values")
        target[ARM_SLICE] = arms
    return CommandFrame(
        q=target,
        dq=np.zeros(31, dtype=np.float64),
        tau=np.zeros(31, dtype=np.float64),
        kp=MUJOCO_HOLD_KP,
        kd=MUJOCO_HOLD_KD,
    )


def blend_mujoco_arm_frame(
    measured_q: Sequence[float],
    start_arm: Sequence[float],
    target_arm: Sequence[float],
    *,
    progress: float,
) -> CommandFrame:
    """Quintic-blend both arms while keeping every other captured joint fixed."""

    phase = float(progress)
    if not math.isfinite(phase) or not 0.0 <= phase <= 1.0:
        raise ValueError("progress must be finite and within [0, 1]")
    start = np.asarray(start_arm, dtype=np.float64)
    target = np.asarray(target_arm, dtype=np.float64)
    if start.shape != (14,) or not np.isfinite(start).all():
        raise ValueError("start_arm must contain 14 finite values")
    if target.shape != (14,) or not np.isfinite(target).all():
        raise ValueError("target_arm must contain 14 finite values")
    amount = 6.0 * phase**5 - 15.0 * phase**4 + 10.0 * phase**3
    return build_mujoco_hold_frame(
        measured_q,
        arm_target=start + amount * (target - start),
    )


def run_mujoco_lowcmd_stream(
    publisher: Any,
    sdk_module: Any,
    frame_supplier: Callable[[], CommandFrame],
    stop_event: threading.Event,
    *,
    rate_hz: float = 100.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    wall_time_ns: Callable[[], int] = time.time_ns,
    progress_callback: Callable[[MujocoStreamStats], None] | None = None,
) -> MujocoStreamStats:
    """Publish complete PJS LowCmd frames until ``stop_event`` is set."""

    rate = float(rate_hz)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("rate_hz must be finite and positive")
    if not hasattr(publisher, "write"):
        raise ValueError("publisher must provide write")
    if not callable(frame_supplier):
        raise ValueError("frame_supplier must be callable")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable")
    if not isinstance(stop_event, threading.Event):
        raise ValueError("stop_event must be a threading.Event")

    period = 1.0 / rate
    next_tick = float(clock())
    sequence = 0
    misses = 0
    max_lateness = 0.0
    message = sdk_module.LowCmd()
    message.kinematic_modes([sdk_module.KinematicMode.PJS] * 5)
    motors = message.motors()
    if len(motors) != 31:
        raise RuntimeError(f"SDK LowCmd expects 31 motors, got {len(motors)}")

    while not stop_event.is_set():
        now = float(clock())
        lateness = max(0.0, now - next_tick)
        max_lateness = max(max_lateness, lateness)
        if lateness > period:
            misses += 1

        frame = frame_supplier()
        if not isinstance(frame, CommandFrame):
            raise ValueError("frame_supplier must return a CommandFrame")
        for index, motor in enumerate(motors):
            motor.id(index)
            motor.q(float(frame.q[index]))
            motor.dq(float(frame.dq[index]))
            motor.tau(float(frame.tau[index]))
            motor.kp(float(frame.kp[index]))
            motor.kd(float(frame.kd[index]))

        timestamp_ns = int(wall_time_ns())
        header = message.header()
        header.seq(sequence)
        header.sec(timestamp_ns // 1_000_000_000)
        header.nanosec(timestamp_ns % 1_000_000_000)
        publisher.write(message)
        sequence += 1
        if progress_callback is not None:
            progress_callback(MujocoStreamStats(sequence, misses, max_lateness))
        next_tick += period
        sleep(max(0.0, next_tick - float(clock())))

    return MujocoStreamStats(sequence, misses, max_lateness)
