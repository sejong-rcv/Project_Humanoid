"""Paced GMR tracker replay with deterministic impairment injection."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from collections.abc import Callable

import numpy as np

from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.gmr import GmrTrajectory
from igris_pyroki.realtime.metrics import RealtimeMetricsSnapshot
from igris_pyroki.realtime.session import RealtimeIKSession
from igris_pyroki.realtime.source import GmrTrackerSource
from igris_pyroki.realtime.types import TrackerSample
from igris_pyroki.result import UpperBodyIKResult
from igris_pyroki.upper_body import RealtimeUpperBodyIK, UpperBodyIK


@dataclass(frozen=True)
class BenchmarkConfig:
    solver_mode: str = "realtime"
    tracker_hz: float = 90.0
    ik_deadline_ms: float = 16.67
    dropout_probability: float = 0.0
    jitter_ms: float = 0.0
    position_noise_mm: float = 0.0
    orientation_noise_deg: float = 0.0
    duration_s: float | None = None
    playback_speed: float = 1.0
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.solver_mode not in {"realtime", "quality"}:
            raise ValueError("solver_mode must be 'realtime' or 'quality'")
        positive = ("tracker_hz", "ik_deadline_ms", "playback_speed")
        non_negative = (
            "jitter_ms",
            "position_noise_mm",
            "orientation_noise_deg",
        )
        for name in positive:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        for name in non_negative:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        probability = float(self.dropout_probability)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("dropout_probability must be finite and in [0, 1]")
        object.__setattr__(self, "dropout_probability", probability)
        if self.duration_s is not None:
            duration = float(self.duration_s)
            if not math.isfinite(duration) or duration <= 0.0:
                raise ValueError("duration_s must be finite and positive")
            object.__setattr__(self, "duration_s", duration)
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ValueError("random_seed must be an integer")


def _multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ]
    )


def _impaired_pose(
    pose: Pose,
    config: BenchmarkConfig,
    rng: np.random.Generator,
) -> Pose:
    position = pose.position + rng.normal(
        0.0, config.position_noise_mm / 1000.0, size=3
    )
    angle = math.radians(float(rng.normal(0.0, config.orientation_noise_deg)))
    axis = rng.normal(size=3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        axis = np.asarray([1.0, 0.0, 0.0])
    else:
        axis /= norm
    half = 0.5 * angle
    perturbation = np.concatenate(([math.cos(half)], math.sin(half) * axis))
    return Pose(position, _multiply_wxyz(perturbation, pose.wxyz))


def impair_sample(
    sample: TrackerSample,
    config: BenchmarkConfig,
    rng: np.random.Generator,
) -> TrackerSample:
    """Apply seeded pose noise while retaining timing and reference state."""
    if not isinstance(sample, TrackerSample):
        raise ValueError("sample must be a TrackerSample")
    if not isinstance(config, BenchmarkConfig):
        raise ValueError("config must be a BenchmarkConfig")
    if config.position_noise_mm == 0.0 and config.orientation_noise_deg == 0.0:
        return sample
    values = sample.targets
    return TrackerSample(
        sequence=sample.sequence,
        captured_at_s=sample.captured_at_s,
        motion_time_s=sample.motion_time_s,
        targets=UpperBodyPoses(
            torso=_impaired_pose(values.torso, config, rng),
            left=_impaired_pose(values.left, config, rng),
            right=_impaired_pose(values.right, config, rng),
        ),
        reference=sample.reference,
    )


def run_gmr_realtime_benchmark(
    trajectory: GmrTrajectory,
    config: BenchmarkConfig = BenchmarkConfig(),
    *,
    ik: UpperBodyIK | None = None,
    on_processed: Callable[[TrackerSample, UpperBodyIKResult], None] | None = None,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    sleeper: Callable[[float], None] = time.sleep,
) -> RealtimeMetricsSnapshot:
    """Replay GMR on wall clock and return a finite metrics snapshot."""
    if not isinstance(trajectory, GmrTrajectory):
        raise ValueError("trajectory must be a GmrTrajectory")
    if not isinstance(config, BenchmarkConfig):
        raise ValueError("config must be a BenchmarkConfig")
    if ik is None:
        solver = (
            RealtimeUpperBodyIK()
            if config.solver_mode == "realtime"
            else UpperBodyIK()
        )
    else:
        solver = ik
    source = GmrTrackerSource(solver, trajectory, tracker_hz=config.tracker_hz)
    scheduled = source.sample_count
    if config.duration_s is not None:
        scheduled = min(scheduled, int(math.ceil(config.duration_s * config.tracker_hz)))
    rng = np.random.default_rng(config.random_seed)
    session = RealtimeIKSession(
        solver,
        ik_deadline_ms=config.ik_deadline_ms,
        on_processed=on_processed,
        clock_ns=clock_ns,
    )
    source_dropouts = 0
    session.start()
    started_ns = int(clock_ns())
    period_ns = 1_000_000_000.0 / config.tracker_hz / config.playback_speed
    try:
        for sequence in range(scheduled):
            deadline_ns = started_ns + int(round(sequence * period_ns))
            remaining_ns = deadline_ns - int(clock_ns())
            if remaining_ns > 0:
                sleeper(remaining_ns / 1_000_000_000.0)
            if float(rng.random()) < config.dropout_probability:
                source_dropouts += 1
                continue
            now_ns = int(clock_ns())
            jitter_s = abs(float(rng.normal(0.0, config.jitter_ms))) / 1000.0
            captured_at_s = max(0.0, now_ns / 1_000_000_000.0 - jitter_s)
            sample = source.sample(sequence, captured_at_s)
            session.publish(impair_sample(sample, config, rng))
    finally:
        session.close()
        session.join()
    return replace(
        session.snapshot(),
        scheduled_samples=scheduled,
        source_dropouts=source_dropouts,
    )
