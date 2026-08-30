"""Atomic metadata and numeric trace recording for real-robot experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Literal

import numpy as np

from igris_pyroki.robot.trajectory_executor import ExecutorStatus
from igris_pyroki.robot.trajectory_planner import PlannedArmTrajectory
from igris_pyroki.robot.types import SessionStatus


ResultKind = Literal["passed", "failed", "aborted"]


def _vector31(values: Sequence[float], label: str) -> np.ndarray:
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain 31 finite values") from exc
    if result.shape != (31,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain 31 finite values")
    return result


def _timestamp(value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError("timestamp_s must be finite and nonnegative")
    return result


def _json_mapping(values: Mapping[str, object], label: str) -> dict[str, object]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{label} must be a mapping")
    result = dict(values)
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON serializable") from exc
    return result


@dataclass(frozen=True)
class ExperimentPaths:
    directory: Path
    metadata: Path
    trace: Path


class ExperimentRecorder:
    """Collect one run and atomically publish JSON/NPZ artifacts on finish."""

    def __init__(
        self,
        root: str | Path,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root)
        if not callable(clock):
            raise ValueError("clock must be callable")
        self._clock = clock
        self._active = False
        self._finished = False
        self._partial: Path | None = None
        self._final: Path | None = None
        self._metadata: dict[str, object] = {}
        self._events: list[dict[str, object]] = []
        self._timestamps: list[float] = []
        self._command_q: list[np.ndarray] = []
        self._measured_q: list[np.ndarray] = []
        self._publish_count: list[int] = []
        self._deadline_misses: list[int] = []
        self._recent_deadline_misses: list[int] = []
        self._executor_submitted: list[int] = []
        self._executor_skipped: list[int] = []
        self._executor_lateness: list[float] = []

    def start_run(
        self,
        profile_name: str,
        plan: PlannedArmTrajectory,
        *,
        metadata: Mapping[str, object],
    ) -> ExperimentPaths:
        if self._active or self._finished:
            raise RuntimeError("experiment run already started")
        if not isinstance(profile_name, str) or not profile_name.strip():
            raise ValueError("profile_name must be a non-empty string")
        if not isinstance(plan, PlannedArmTrajectory):
            raise ValueError("plan must be a PlannedArmTrajectory")
        user_metadata = _json_mapping(metadata, "metadata")
        epoch = float(self._clock())
        if not math.isfinite(epoch) or epoch < 0.0:
            raise ValueError("clock must return a finite nonnegative epoch")
        stamp = datetime.fromtimestamp(epoch, tz=timezone.utc).strftime(
            "%Y%m%dT%H%M%S.%fZ"
        )
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", profile_name.strip()).strip("-.")
        if not slug:
            raise ValueError("profile_name must contain a filename-safe character")
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.root / f"{stamp}-{slug}"
        partial = self.root / f".{stamp}-{slug}.partial"
        partial.mkdir()
        self._partial = partial
        self._final = final
        self._metadata = {
            "profile_name": profile_name.strip(),
            "started_at_utc": stamp,
            "metadata": user_metadata,
            "plan": {
                "rate_hz": plan.command.rate_hz,
                "frames": int(plan.command.full_q.shape[0]),
                "duration_s": plan.command.duration_s,
                "max_joint_velocity_rad_s": plan.command.max_joint_velocity_rad_s,
                "max_joint_acceleration_rad_s2": plan.command.max_joint_acceleration_rad_s2,
                "max_position_residual_m": plan.max_position_residual_m,
                "max_orientation_residual_rad": plan.max_orientation_residual_rad,
                "min_collision_distance_m": (
                    plan.min_collision_distance_m
                    if math.isfinite(plan.min_collision_distance_m)
                    else None
                ),
                "time_scale": plan.time_scale,
            },
        }
        self._active = True
        return self._paths(partial)

    def record_sample(
        self,
        timestamp_s: float,
        command_q: Sequence[float],
        measured_q: Sequence[float],
        session: SessionStatus,
        executor: ExecutorStatus,
    ) -> None:
        self._require_active()
        if not isinstance(session, SessionStatus):
            raise ValueError("session must be a SessionStatus")
        if not isinstance(executor, ExecutorStatus):
            raise ValueError("executor must be an ExecutorStatus")
        timestamp = _timestamp(timestamp_s)
        if self._timestamps and timestamp < self._timestamps[-1]:
            raise ValueError("sample timestamps must not move backwards")
        command = _vector31(command_q, "command_q")
        measured = _vector31(measured_q, "measured_q")
        self._timestamps.append(timestamp)
        self._command_q.append(command)
        self._measured_q.append(measured)
        self._publish_count.append(session.publish_count)
        self._deadline_misses.append(session.deadline_miss_count)
        self._recent_deadline_misses.append(session.recent_deadline_miss_count)
        self._executor_submitted.append(executor.submitted_samples)
        self._executor_skipped.append(executor.skipped_samples)
        self._executor_lateness.append(executor.max_lateness_s)

    def record_event(
        self,
        name: str,
        timestamp_s: float,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self._require_active()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("event name must be a non-empty string")
        event = {
            "name": name.strip(),
            "timestamp_s": _timestamp(timestamp_s),
            "details": _json_mapping(details or {}, "event details"),
        }
        self._events.append(event)

    def finish(self, result: ResultKind) -> ExperimentPaths:
        self._require_active()
        if result not in ("passed", "failed", "aborted"):
            raise ValueError("result must be passed, failed, or aborted")
        assert self._partial is not None and self._final is not None
        partial, final = self._partial, self._final
        metadata_path = partial / "metadata.json"
        trace_path = partial / "trace.npz"
        payload = dict(self._metadata)
        payload["result"] = result
        payload["events"] = list(self._events)
        payload["sample_count"] = len(self._timestamps)
        try:
            metadata_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            np.savez_compressed(
                trace_path,
                timestamp_s=np.asarray(self._timestamps, dtype=np.float64),
                command_q=self._stack_q(self._command_q),
                measured_q=self._stack_q(self._measured_q),
                publish_count=np.asarray(self._publish_count, dtype=np.int64),
                deadline_miss_count=np.asarray(self._deadline_misses, dtype=np.int64),
                recent_deadline_miss_count=np.asarray(
                    self._recent_deadline_misses, dtype=np.int64
                ),
                executor_submitted_samples=np.asarray(
                    self._executor_submitted, dtype=np.int64
                ),
                executor_skipped_samples=np.asarray(
                    self._executor_skipped, dtype=np.int64
                ),
                executor_max_lateness_s=np.asarray(
                    self._executor_lateness, dtype=np.float64
                ),
            )
            for path in (metadata_path, trace_path):
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
            os.replace(partial, final)
        except Exception:
            shutil.rmtree(partial, ignore_errors=True)
            self._active = False
            self._finished = True
            raise
        self._active = False
        self._finished = True
        return self._paths(final)

    def _require_active(self) -> None:
        if self._finished:
            raise RuntimeError("experiment run is already finished")
        if not self._active:
            raise RuntimeError("start_run() must be called first")

    @staticmethod
    def _stack_q(values: list[np.ndarray]) -> np.ndarray:
        return np.empty((0, 31), dtype=np.float64) if not values else np.stack(values)

    @staticmethod
    def _paths(directory: Path) -> ExperimentPaths:
        return ExperimentPaths(
            directory=directory,
            metadata=directory / "metadata.json",
            trace=directory / "trace.npz",
        )


__all__ = ["ExperimentPaths", "ExperimentRecorder", "ResultKind"]
