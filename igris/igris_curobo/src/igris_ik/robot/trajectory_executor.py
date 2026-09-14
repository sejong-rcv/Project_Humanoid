"""Deadline-aware replay of prevalidated arm joint trajectories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import threading
import time

import numpy as np

from igris_ik.robot.trajectory_planner import ArmJointTrajectory


SubmitFrame = Callable[[np.ndarray, int], bool]


@dataclass(frozen=True)
class ExecutorStatus:
    running: bool
    completed: bool
    aborted: bool
    submitted_samples: int
    skipped_samples: int
    max_lateness_s: float
    effective_update_rate_hz: float | None
    error: str | None
    max_original_lateness_s: float = 0.0


class TrajectoryExecutor:
    """Replay by wall-clock index and never burst stale samples."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[float], None] = time.sleep,
        max_lateness_s: float = 0.05,
    ) -> None:
        if not callable(clock) or not callable(wait):
            raise ValueError("clock and wait must be callable")
        self._clock = clock
        self._wait = wait
        if not math.isfinite(max_lateness_s) or max_lateness_s <= 0:
            raise ValueError("max_lateness_s must be finite and positive")
        self._lateness_limit = max_lateness_s
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._started = False
        self._freeze_requested = False
        self._running = False
        self._completed = False
        self._aborted = False
        self._submitted_samples = 0
        self._skipped_samples = 0
        self._max_lateness_s = 0.0
        self._max_original_lateness_s = 0.0
        self._first_submit_s: float | None = None
        self._last_submit_s: float | None = None
        self._error: str | None = None

    def run(self, plan: ArmJointTrajectory, submit: SubmitFrame) -> None:
        """Run on the calling thread, for transports whose sockets have one owner."""
        if not isinstance(plan, ArmJointTrajectory) or not callable(submit):
            raise ValueError("expected ArmJointTrajectory and callable submit")
        with self._lock:
            if self._started:
                raise RuntimeError("executor already started")
            self._started = self._running = True
        self._run(plan, submit)

    def start(self, plan: ArmJointTrajectory, submit: SubmitFrame) -> None:
        if not isinstance(plan, ArmJointTrajectory):
            raise ValueError("plan must be an ArmJointTrajectory")
        if not callable(submit):
            raise ValueError("submit must be callable")
        with self._lock:
            if self._started:
                raise RuntimeError("executor already started")
            self._started = True
            self._freeze_requested = False
            self._running = True
            self._thread = threading.Thread(
                target=self._run,
                args=(plan, submit),
                name="igris-arm-trajectory",
                daemon=False,
            )
            thread = self._thread
        thread.start()

    def freeze(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._freeze_requested = True

    def join(self, timeout: float | None = None) -> None:
        with self._lock:
            thread = self._thread
        if thread is None:
            return
        thread.join(timeout=timeout)
        if thread.is_alive():
            raise TimeoutError("trajectory executor did not stop before timeout")

    def status(self) -> ExecutorStatus:
        with self._lock:
            effective_rate: float | None = None
            if (
                self._submitted_samples >= 2
                and self._first_submit_s is not None
                and self._last_submit_s is not None
                and self._last_submit_s > self._first_submit_s
            ):
                effective_rate = (self._submitted_samples - 1) / (
                    self._last_submit_s - self._first_submit_s
                )
            return ExecutorStatus(
                running=self._running,
                completed=self._completed,
                aborted=self._aborted,
                submitted_samples=self._submitted_samples,
                skipped_samples=self._skipped_samples,
                max_lateness_s=self._max_lateness_s,
                effective_update_rate_hz=effective_rate,
                error=self._error,
                max_original_lateness_s=self._max_original_lateness_s,
            )

    def _run(self, plan: ArmJointTrajectory, submit: SubmitFrame) -> None:
        started_s = float(self._clock())
        last_index = plan.full_q.shape[0] - 1
        next_index = 0
        try:
            while next_index <= last_index:
                with self._lock:
                    if self._freeze_requested:
                        self._aborted = True
                        break
                now = float(self._clock())
                if not math.isfinite(now):
                    self._abort("clock returned a non-finite value")
                    break
                # Measure against the next *unsent* sample before skipping. Using
                # the new wall index hides whole-period stalls (200 ms -> 0 ms).
                missed_deadline = now - (started_s + next_index / plan.rate_hz)
                with self._lock:
                    self._max_original_lateness_s = max(self._max_original_lateness_s, missed_deadline)
                if missed_deadline > self._lateness_limit:
                    with self._lock:
                        self._max_lateness_s = max(self._max_lateness_s, missed_deadline)
                    self._abort("executor_lateness")
                    break
                wall_index = max(0, int(math.floor((now - started_s) * plan.rate_hz + 1e-12)))
                target_index = min(wall_index, last_index)
                if target_index < next_index:
                    deadline = started_s + next_index / plan.rate_hz
                    self._wait(max(0.0, deadline - now))
                    continue
                skipped = target_index - next_index
                deadline = started_s + target_index / plan.rate_hz
                lateness = max(0.0, now - deadline)
                with self._lock:
                    if self._freeze_requested:
                        self._aborted = True
                        break
                    self._skipped_samples += skipped
                    self._max_lateness_s = max(self._max_lateness_s, lateness)
                try:
                    accepted = submit(plan.full_q[target_index], target_index)
                except Exception as exc:
                    self._abort(f"submit_exception: {exc}")
                    break
                if accepted is not True:
                    self._abort("submit_rejected")
                    break
                submitted_s = float(self._clock())
                with self._lock:
                    self._submitted_samples += 1
                    if self._first_submit_s is None:
                        self._first_submit_s = submitted_s
                    self._last_submit_s = submitted_s
                next_index = target_index + 1
                if target_index == last_index:
                    with self._lock:
                        self._completed = True
                    break
        except Exception as exc:
            self._abort(f"executor_exception: {exc}")
        finally:
            with self._lock:
                self._running = False

    def _abort(self, error: str) -> None:
        with self._lock:
            self._aborted = True
            self._error = str(error)


__all__ = ["ExecutorStatus", "SubmitFrame", "TrajectoryExecutor"]
