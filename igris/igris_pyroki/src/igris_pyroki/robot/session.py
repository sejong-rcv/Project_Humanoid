"""Guarded snapshot handover for a single real-robot LowCmd writer."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import threading
import time
from typing import Protocol

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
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

    def start_stream(
        self, frame: CommandFrame, command_timeout_s: float
    ) -> None: ...

    def prepare_stream(
        self, frame: CommandFrame, command_timeout_s: float
    ) -> None: ...

    def update_stream(
        self, frame: CommandFrame, smoothing_seconds: float
    ) -> None: ...

    def stream_counts(self) -> tuple[int, int]: ...

    def stop_stream(self) -> None: ...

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
        self._outbound_lock = threading.RLock()
        self._state = ControlState.MONITOR
        self._started = False
        self._activating = False
        self._latest_lowcmd: LowCmdSnapshot | None = None
        self._latest_lowstate: LowStateSnapshot | None = None
        self._captured: LowCmdSnapshot | None = None
        self._composer: CapturedCommandComposer | None = None
        self._last_source_command_s: float | None = None
        self._fault_reason: str | None = None
        self._last_deadline_miss_count = 0
        self._deadline_miss_events: deque[tuple[float, int]] = deque()
        self._recent_deadline_miss_count = 0
        self._stream_started_s: float | None = None
        self._stream_prepared_s: float | None = None
        self._last_stream_echo_s: float | None = None
        self._echo_frames: list[CommandFrame] = []
        self._publish_samples: deque[tuple[float, int]] = deque()
        self._publish_rate_hz: float | None = None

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
            if self._state in (ControlState.ACTIVE, ControlState.FAULT_LOCKED) or self._activating:
                if self._matches_stream_echo_locked(snapshot):
                    self._last_stream_echo_s = snapshot.received_at_s
                else:
                    self._last_source_command_s = snapshot.received_at_s
                    if self._state in (
                        ControlState.ACTIVE,
                        ControlState.FAULT_LOCKED,
                    ):
                        self._enter_fault_locked("unexpected_lowcmd_source")
                return
            self._last_source_command_s = snapshot.received_at_s
            if self._state is ControlState.READY:
                self._state = ControlState.CAPTURED

    def on_lowstate(self, snapshot: LowStateSnapshot) -> None:
        if not isinstance(snapshot, LowStateSnapshot):
            raise ValueError("snapshot must be a LowStateSnapshot")
        with self._lock:
            if self._state is not ControlState.CLOSED:
                self._latest_lowstate = snapshot

    def capture(self) -> None:
        with self._outbound_lock:
            now = float(self._clock())
            with self._lock:
                if self._state is not ControlState.MONITOR:
                    raise RuntimeError("capture is only allowed from MONITOR")
                if self._latest_lowcmd is None:
                    raise RuntimeError("LowCmd has not been received")
                if self._latest_lowstate is None:
                    raise RuntimeError("LowState has not been received")
                if (
                    now - self._latest_lowstate.received_at_s
                    > self.config.lowstate_timeout_s
                ):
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
                maximum_feedforward = float(
                    max(
                        np.max(np.abs(self._latest_lowcmd.dq)),
                        np.max(np.abs(self._latest_lowcmd.tau)),
                    )
                )
                if maximum_feedforward > self.config.capture_feedforward_tolerance:
                    raise RuntimeError(
                        "captured dq/tau must be zero for the current native streamer"
                    )
                captured = self._latest_lowcmd
                composer = CapturedCommandComposer(
                    captured,
                    velocity_limit_rad_s=self.config.arm_velocity_limit_rad_s,
                )
                frame = composer.initial_frame(now_s=now)
            if self.enable_lowcmd:
                self.transport.prepare_stream(
                    frame, self.config.native_command_timeout_s
                )
            with self._lock:
                self._captured = captured
                self._composer = composer
                self._last_source_command_s = captured.received_at_s
                self._stream_prepared_s = now if self.enable_lowcmd else None
                self._fault_reason = None
                self._state = ControlState.CAPTURED

    def poll(self) -> None:
        with self._outbound_lock:
            now = float(self._clock())
            publish_count, deadline_misses = self.transport.stream_counts()
            heartbeat_frame: CommandFrame | None = None
            with self._lock:
                if self._state in (
                    ControlState.CLOSED,
                    ControlState.MONITOR,
                    ControlState.RELEASED,
                ):
                    return
                lowstate_is_fresh = self._lowstate_is_fresh_locked(now)
                if self._state in (ControlState.CAPTURED, ControlState.READY):
                    source_is_quiet = (
                        self._last_source_command_s is not None
                        and now - self._last_source_command_s
                        >= self.config.source_quiet_period_s
                    )
                    stream_is_warm = (
                        not self.enable_lowcmd
                        or (
                            self._stream_prepared_s is not None
                            and now - self._stream_prepared_s
                            >= self.config.publisher_warmup_s
                        )
                    )
                    self._state = (
                        ControlState.READY
                        if source_is_quiet and lowstate_is_fresh and stream_is_warm
                        else ControlState.CAPTURED
                    )
                    return
                if self._state is ControlState.ACTIVE:
                    self._update_publish_rate_locked(now, publish_count)
                    recent_deadline_misses = self._update_deadline_window_locked(
                        now, deadline_misses
                    )
                    echo_stamp = self._last_stream_echo_s or self._stream_started_s
                    if not lowstate_is_fresh:
                        self._enter_fault_locked("lowstate_timeout")
                    elif (
                        recent_deadline_misses
                        > self.config.max_deadline_miss_delta
                    ):
                        self._enter_fault_locked("stream_deadline_misses")
                    elif (
                        echo_stamp is None
                        or now - echo_stamp > self.config.stream_echo_timeout_s
                    ):
                        self._enter_fault_locked("stream_echo_timeout")
                    elif self._composer is None:
                        self._enter_fault_locked("missing_command_composer")
                    else:
                        current_frame = self._composer.freeze_arms()
                        state = self._latest_lowstate
                        assert state is not None
                        fixed_error = float(
                            np.max(
                                np.abs(
                                    state.q_joint[FIXED_SDK_INDICES]
                                    - current_frame.q[FIXED_SDK_INDICES]
                                )
                            )
                        )
                        arm_error = float(
                            np.max(
                                np.abs(
                                    state.q_joint[ARM_SDK_INDICES]
                                    - current_frame.q[ARM_SDK_INDICES]
                                )
                            )
                        )
                        if (
                            fixed_error
                            > self.config.fixed_axis_tracking_error_limit_rad
                        ):
                            self._enter_fault_locked("fixed_axis_tracking_error")
                        elif arm_error > self.config.arm_tracking_error_limit_rad:
                            self._enter_fault_locked("arm_tracking_error")
                        else:
                            heartbeat_frame = self._composer.heartbeat(now_s=now)

            if heartbeat_frame is not None:
                self._send_frame_locked(heartbeat_frame)

    def activate(self) -> None:
        with self._outbound_lock:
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
                self._remember_echo_frame_locked(frame)
                self._stream_started_s = now
                self._last_stream_echo_s = None
                self._activating = True

            try:
                self.transport.start_stream(
                    frame, self.config.native_command_timeout_s
                )
                publish_count, deadline_misses = self.transport.stream_counts()
                with self._lock:
                    if self._last_source_command_s != source_stamp:
                        self._enter_fault_locked("handover_source_detected")
                        raise RuntimeError("a source LowCmd arrived during handover")
                    self._last_deadline_miss_count = deadline_misses
                    self._deadline_miss_events.clear()
                    self._recent_deadline_miss_count = 0
                    self._publish_samples.clear()
                    self._publish_samples.append((now, publish_count))
                    self._publish_rate_hz = None
                    self._state = ControlState.ACTIVE
            except Exception:
                with self._lock:
                    if self._state is not ControlState.FAULT_LOCKED:
                        self._enter_fault_locked("activation_failed")
                raise
            finally:
                with self._lock:
                    self._activating = False

    def submit_ik(self, result: IKResult) -> bool:
        if not isinstance(result, IKResult):
            raise ValueError("result must be an IKResult")
        if not result.success:
            return False
        return self.submit_arm_configuration(result.configuration)

    def submit_arm_configuration(
        self, configuration: RobotConfiguration
    ) -> bool:
        if not isinstance(configuration, RobotConfiguration):
            raise ValueError("configuration must be a RobotConfiguration")
        with self._outbound_lock:
            with self._lock:
                if self._state is not ControlState.ACTIVE:
                    return False
                if self._composer is None:
                    self._enter_fault_locked("missing_command_composer")
                    return False
                try:
                    frame = self._composer.condition_arm_configuration(
                        configuration, now_s=float(self._clock())
                    )
                except Exception:
                    self._enter_fault_locked("command_conditioning_error")
                    return False
            return self._send_frame_locked(frame)

    def captured_configuration(self) -> RobotConfiguration | None:
        with self._lock:
            if self._captured is None:
                return None
            return RobotConfiguration.from_sdk(self._captured.q)

    def capture_arm_error_rad(self) -> float | None:
        with self._lock:
            if self._captured is None or self._composer is None:
                return None
            current = self._composer.freeze_arms()
            return float(
                np.max(
                    np.abs(
                        current.q[ARM_SDK_INDICES]
                        - self._captured.q[ARM_SDK_INDICES]
                    )
                )
            )

    def release_control(self) -> None:
        """Release writer ownership only after returning safely to capture."""
        with self._outbound_lock:
            now = float(self._clock())
            with self._lock:
                if self._state is not ControlState.ACTIVE:
                    raise RuntimeError("control can only be released while ACTIVE")
                if not self._lowstate_is_fresh_locked(now):
                    raise RuntimeError("fresh LowState is required for release")
                if self._composer is None or self._captured is None:
                    raise RuntimeError("captured command is unavailable")
                state = self._latest_lowstate
                assert state is not None
                current = self._composer.freeze_arms()
                tracking_error = float(
                    np.max(
                        np.abs(
                            state.q_joint[ARM_SDK_INDICES]
                            - current.q[ARM_SDK_INDICES]
                        )
                    )
                )
                if tracking_error > 0.05:
                    raise RuntimeError("arm tracking error is unsafe for release")
                capture_error = float(
                    np.max(
                        np.abs(
                            current.q[ARM_SDK_INDICES]
                            - self._captured.q[ARM_SDK_INDICES]
                        )
                    )
                )
                if capture_error > 0.01:
                    raise RuntimeError("arms must return to the capture pose before release")
            try:
                self.transport.stop_stream()
            except Exception:
                with self._lock:
                    self._enter_fault_locked("stream_release_failed")
                raise
            with self._lock:
                self._state = ControlState.RELEASED
                self._stream_started_s = None
                self._last_stream_echo_s = None
                self._echo_frames.clear()
                self._publish_samples.clear()
                self._publish_rate_hz = None

    def freeze_arms(self) -> None:
        with self._outbound_lock:
            with self._lock:
                if self._state is not ControlState.ACTIVE or self._composer is None:
                    raise RuntimeError("arms can only be frozen while ACTIVE")
                frame = self._composer.freeze_arms()
            self._send_frame_locked(frame)

    def reset_fault(self) -> None:
        with self._outbound_lock:
            now = float(self._clock())
            _, deadline_misses = self.transport.stream_counts()
            with self._lock:
                if self._state is not ControlState.FAULT_LOCKED:
                    raise RuntimeError("session is not FAULT_LOCKED")
                if self._fault_reason not in (
                    "lowstate_timeout",
                    "stream_deadline_misses",
                ):
                    raise RuntimeError("this fault requires a new session")
                if not self._lowstate_is_fresh_locked(now):
                    raise RuntimeError("fresh LowState is required to reset fault")
                if (
                    self._last_stream_echo_s is None
                    or now - self._last_stream_echo_s
                    > self.config.stream_echo_timeout_s
                ):
                    raise RuntimeError(
                        "fresh LowCmd stream echo is required to reset fault"
                    )
                self._fault_reason = None
                self._last_deadline_miss_count = deadline_misses
                self._deadline_miss_events.clear()
                self._recent_deadline_miss_count = 0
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
                self._recent_deadline_miss_count,
                self._publish_rate_hz,
            )

    def latest_lowstate(self) -> LowStateSnapshot | None:
        with self._lock:
            return self._latest_lowstate

    def latest_command_frame(self) -> CommandFrame | None:
        with self._lock:
            return None if self._composer is None else self._composer.freeze_arms()

    def close(self) -> None:
        with self._outbound_lock:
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
            if (
                self.enable_lowcmd
                and (
                    self._stream_prepared_s is None
                    or now - self._stream_prepared_s
                    < self.config.publisher_warmup_s
                )
            ):
                blockers.append("stream_not_warmed_up")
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

    def _update_deadline_window_locked(
        self, now: float, deadline_miss_count: int
    ) -> int:
        if deadline_miss_count < self._last_deadline_miss_count:
            self._deadline_miss_events.clear()
            delta = deadline_miss_count
        else:
            delta = deadline_miss_count - self._last_deadline_miss_count
        self._last_deadline_miss_count = deadline_miss_count
        if delta:
            self._deadline_miss_events.append((now, delta))
        cutoff = now - self.config.deadline_miss_window_s
        while self._deadline_miss_events and self._deadline_miss_events[0][0] <= cutoff:
            self._deadline_miss_events.popleft()
        self._recent_deadline_miss_count = sum(
            count for _, count in self._deadline_miss_events
        )
        return self._recent_deadline_miss_count

    def _update_publish_rate_locked(self, now: float, publish_count: int) -> None:
        if self._publish_samples and now <= self._publish_samples[-1][0]:
            self._publish_samples[-1] = (now, publish_count)
        else:
            self._publish_samples.append((now, publish_count))
        cutoff = now - 1.0
        while len(self._publish_samples) > 1 and self._publish_samples[0][0] < cutoff:
            self._publish_samples.popleft()
        oldest_time, oldest_count = self._publish_samples[0]
        elapsed = now - oldest_time
        if elapsed > 0.0 and publish_count >= oldest_count:
            self._publish_rate_hz = (publish_count - oldest_count) / elapsed

    def _send_frame_locked(self, frame: CommandFrame) -> bool:
        with self._lock:
            if self._state is not ControlState.ACTIVE:
                return False
            self._remember_echo_frame_locked(frame)
            try:
                self.transport.update_stream(frame, self.config.smoothing_seconds)
            except Exception:
                self._enter_fault_locked("stream_update_failed")
                raise
            return True

    def _remember_echo_frame_locked(self, frame: CommandFrame) -> None:
        self._echo_frames.append(frame)
        del self._echo_frames[:-4]

    def _matches_stream_echo_locked(self, snapshot: LowCmdSnapshot) -> bool:
        if not np.all(snapshot.kinematic_modes == 1):
            return False
        for frame in self._echo_frames:
            if all(
                np.allclose(
                    getattr(snapshot, name),
                    getattr(frame, name),
                    rtol=0.0,
                    atol=2.0e-6,
                )
                for name in ("q", "dq", "tau", "kp", "kd")
            ):
                return True
        return False
