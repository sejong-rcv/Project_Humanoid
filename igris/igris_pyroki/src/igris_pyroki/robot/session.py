"""Guarded snapshot handover for a single real-robot LowCmd writer."""

from __future__ import annotations

from collections.abc import Callable
import threading
import time
from typing import Protocol

import numpy as np

from igris_pyroki.result import IKResult
from igris_pyroki.robot.command import CapturedCommandComposer
from igris_pyroki.robot.types import (
    CommandFrame,
    ControlState,
    LowCmdSnapshot,
    LowStateSnapshot,
    RobotControlConfig,
    SessionStatus,
)


class RobotTransport(Protocol):
    def start(
        self,
        on_lowcmd: Callable[[LowCmdSnapshot], None],
        on_lowstate: Callable[[LowStateSnapshot], None],
    ) -> None: ...

    def stop_command_capture(self) -> None: ...

    def start_stream(
        self, frame: CommandFrame, command_timeout_s: float
    ) -> None: ...

    def update_stream(
        self, frame: CommandFrame, smoothing_seconds: float
    ) -> None: ...

    def stream_counts(self) -> tuple[int, int]: ...

    def close(self) -> None: ...


class RealRobotSession:
    """Coordinate command capture, quiet handover, conditioning, and faults."""

    def __init__(
        self,
        transport: RobotTransport,
        *,
        config: RobotControlConfig | None = None,
        enable_lowcmd: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if type(enable_lowcmd) is not bool:
            raise ValueError("enable_lowcmd must be bool")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self.transport = transport
        self.config = RobotControlConfig() if config is None else config
        if not isinstance(self.config, RobotControlConfig):
            raise ValueError("config must be a RobotControlConfig")
        self.enable_lowcmd = enable_lowcmd
        self._clock = clock
        self._lock = threading.RLock()
        self._state = ControlState.MONITOR
        self._started = False
        self._activating = False
        self._latest_lowcmd: LowCmdSnapshot | None = None
        self._latest_lowstate: LowStateSnapshot | None = None
        self._captured: LowCmdSnapshot | None = None
        self._composer: CapturedCommandComposer | None = None
        self._last_source_command_s: float | None = None
        self._fault_reason: str | None = None
        self._deadline_miss_baseline = 0

    def start(self) -> None:
        with self._lock:
            if self._state is ControlState.CLOSED:
                raise RuntimeError("session is closed")
            if self._started:
                return
            self._started = True
        try:
            self.transport.start(self.on_lowcmd, self.on_lowstate)
        except Exception:
            with self._lock:
                self._started = False
            raise

    def on_lowcmd(self, snapshot: LowCmdSnapshot) -> None:
        if not isinstance(snapshot, LowCmdSnapshot):
            raise ValueError("snapshot must be a LowCmdSnapshot")
        with self._lock:
            if self._state is ControlState.CLOSED:
                return
            self._latest_lowcmd = snapshot
            self._last_source_command_s = snapshot.received_at_s
            if self._state is ControlState.READY:
                self._state = ControlState.CAPTURED
            elif self._state is ControlState.ACTIVE and not self._activating:
                self._enter_fault_locked("unexpected_lowcmd_source")

    def on_lowstate(self, snapshot: LowStateSnapshot) -> None:
        if not isinstance(snapshot, LowStateSnapshot):
            raise ValueError("snapshot must be a LowStateSnapshot")
        with self._lock:
            if self._state is not ControlState.CLOSED:
                self._latest_lowstate = snapshot

    def capture(self) -> None:
        now = float(self._clock())
        with self._lock:
            if self._state is not ControlState.MONITOR:
                raise RuntimeError("capture is only allowed from MONITOR")
            if self._latest_lowcmd is None:
                raise RuntimeError("LowCmd has not been received")
            if self._latest_lowstate is None:
                raise RuntimeError("LowState has not been received")
            if now - self._latest_lowstate.received_at_s > self.config.lowstate_timeout_s:
                raise RuntimeError("LowState is stale")
            if not np.all(self._latest_lowcmd.kinematic_modes == 1):
                raise RuntimeError("captured LowCmd must use PJS for all groups")
            maximum_error = float(
                np.max(
                    np.abs(
                        self._latest_lowcmd.q - self._latest_lowstate.q_joint
                    )
                )
            )
            if maximum_error > self.config.capture_position_tolerance_rad:
                raise RuntimeError(
                    "captured command/state position error exceeds tolerance"
                )
            self._captured = self._latest_lowcmd
            self._composer = CapturedCommandComposer(
                self._captured,
                velocity_limit_rad_s=self.config.arm_velocity_limit_rad_s,
            )
            self._composer.initial_frame(now_s=now)
            self._last_source_command_s = self._latest_lowcmd.received_at_s
            self._fault_reason = None
            self._state = ControlState.CAPTURED

    def poll(self) -> None:
        now = float(self._clock())
        publish_count, deadline_misses = self.transport.stream_counts()
        del publish_count
        heartbeat_frame: CommandFrame | None = None
        with self._lock:
            if self._state in (ControlState.CLOSED, ControlState.MONITOR):
                return
            lowstate_is_fresh = self._lowstate_is_fresh_locked(now)
            if self._state in (ControlState.CAPTURED, ControlState.READY):
                source_is_quiet = (
                    self._last_source_command_s is not None
                    and now - self._last_source_command_s
                    >= self.config.source_quiet_period_s
                )
                self._state = (
                    ControlState.READY
                    if source_is_quiet and lowstate_is_fresh
                    else ControlState.CAPTURED
                )
                return
            if self._state is ControlState.ACTIVE:
                if not lowstate_is_fresh:
                    self._enter_fault_locked("lowstate_timeout")
                elif (
                    deadline_misses - self._deadline_miss_baseline
                    > self.config.max_deadline_miss_delta
                ):
                    self._enter_fault_locked("stream_deadline_misses")
                elif self._composer is None:
                    self._enter_fault_locked("missing_command_composer")
                else:
                    heartbeat_frame = self._composer.freeze_arms()

        if heartbeat_frame is not None:
            self._update_stream_or_fault(heartbeat_frame)

    def activate(self) -> None:
        now = float(self._clock())
        with self._lock:
            if self._state is not ControlState.READY:
                raise RuntimeError("session is not READY")
            if not self.enable_lowcmd:
                raise RuntimeError("LowCmd publication is disabled")
            if not self._lowstate_is_fresh_locked(now):
                self._state = ControlState.CAPTURED
                raise RuntimeError("fresh LowState is required")
            if self._composer is None:
                raise RuntimeError("no captured command is available")
            source_stamp = self._last_source_command_s
            frame = self._composer.initial_frame(now_s=now)
            self._activating = True

        try:
            self.transport.stop_command_capture()
            with self._lock:
                if self._last_source_command_s != source_stamp:
                    self._state = ControlState.CAPTURED
                    raise RuntimeError("a source LowCmd arrived during handover")
            self.transport.start_stream(
                frame, self.config.native_command_timeout_s
            )
            _, deadline_misses = self.transport.stream_counts()
            with self._lock:
                self._deadline_miss_baseline = deadline_misses
                self._state = ControlState.ACTIVE
        except Exception:
            with self._lock:
                if self._state is not ControlState.CAPTURED:
                    self._enter_fault_locked("activation_failed")
            raise
        finally:
            with self._lock:
                self._activating = False

    def submit_ik(self, result: IKResult) -> bool:
        if not isinstance(result, IKResult):
            raise ValueError("result must be an IKResult")
        with self._lock:
            if self._state is not ControlState.ACTIVE or not result.success:
                return False
            if self._composer is None:
                self._enter_fault_locked("missing_command_composer")
                return False
            try:
                frame = self._composer.condition_arm_target(
                    result.configuration, now_s=float(self._clock())
                )
            except Exception:
                self._enter_fault_locked("command_conditioning_error")
                return False
        self._update_stream_or_fault(frame)
        return True

    def freeze_arms(self) -> None:
        with self._lock:
            if self._state is not ControlState.ACTIVE or self._composer is None:
                raise RuntimeError("arms can only be frozen while ACTIVE")
            frame = self._composer.freeze_arms()
        self._update_stream_or_fault(frame)

    def reset_fault(self) -> None:
        now = float(self._clock())
        _, deadline_misses = self.transport.stream_counts()
        with self._lock:
            if self._state is not ControlState.FAULT_LOCKED:
                raise RuntimeError("session is not FAULT_LOCKED")
            if not self._lowstate_is_fresh_locked(now):
                raise RuntimeError("fresh LowState is required to reset fault")
            self._fault_reason = None
            self._deadline_miss_baseline = deadline_misses
            self._state = ControlState.ACTIVE

    def status(self) -> SessionStatus:
        now = float(self._clock())
        publish_count, deadline_misses = self.transport.stream_counts()
        with self._lock:
            lowcmd_age = self._age(now, self._latest_lowcmd)
            lowstate_age = self._age(now, self._latest_lowstate)
            blockers = self._blockers_locked(now)
            return SessionStatus(
                self._state,
                blockers,
                self._fault_reason,
                lowcmd_age,
                lowstate_age,
                publish_count,
                deadline_misses,
            )

    def latest_lowstate(self) -> LowStateSnapshot | None:
        with self._lock:
            return self._latest_lowstate

    def latest_command_frame(self) -> CommandFrame | None:
        with self._lock:
            return None if self._composer is None else self._composer.freeze_arms()

    def close(self) -> None:
        with self._lock:
            if self._state is ControlState.CLOSED:
                return
            self._state = ControlState.CLOSED
        self.transport.close()

    @staticmethod
    def _age(
        now: float, snapshot: LowCmdSnapshot | LowStateSnapshot | None
    ) -> float | None:
        return None if snapshot is None else max(0.0, now - snapshot.received_at_s)

    def _lowstate_is_fresh_locked(self, now: float) -> bool:
        age = self._age(now, self._latest_lowstate)
        return age is not None and age <= self.config.lowstate_timeout_s

    def _blockers_locked(self, now: float) -> tuple[str, ...]:
        blockers: list[str] = []
        if self._state is ControlState.MONITOR:
            if self._latest_lowcmd is None:
                blockers.append("lowcmd_missing")
            if self._latest_lowstate is None:
                blockers.append("lowstate_missing")
        if self._state in (ControlState.CAPTURED, ControlState.READY):
            if not self._lowstate_is_fresh_locked(now):
                blockers.append("lowstate_stale")
            if (
                self._last_source_command_s is None
                or now - self._last_source_command_s
                < self.config.source_quiet_period_s
            ):
                blockers.append("source_not_quiet")
        if not self.enable_lowcmd and self._state in (
            ControlState.MONITOR,
            ControlState.CAPTURED,
            ControlState.READY,
        ):
            blockers.append("lowcmd_disabled")
        if self._state is ControlState.FAULT_LOCKED and self._fault_reason:
            blockers.append(self._fault_reason)
        return tuple(blockers)

    def _enter_fault_locked(self, reason: str) -> None:
        self._fault_reason = reason
        self._state = ControlState.FAULT_LOCKED

    def _update_stream_or_fault(self, frame: CommandFrame) -> None:
        try:
            self.transport.update_stream(frame, self.config.smoothing_seconds)
        except Exception:
            with self._lock:
                self._enter_fault_locked("stream_update_failed")
            raise
