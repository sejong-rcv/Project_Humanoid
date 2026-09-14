"""Read-only VIVE neutral-calibration and preview orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from threading import Event, Lock, Thread
import time
from typing import Callable, Protocol

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import UpperBodyPoses
from igris_pyroki.realtime.home import HomeState, HomeStatus, RobotHomeDetector
from igris_pyroki.realtime.neutral import (
    MountConfiguration,
    NeutralMapper,
    NeutralMapperConfig,
)
from igris_pyroki.realtime.session import RealtimeIKSession
from igris_pyroki.realtime.target_generator import (
    GeneratedTarget,
    StreamingTargetGenerator,
    TargetGeneratorConfig,
)
from igris_pyroki.realtime.types import TrackerSample
from igris_pyroki.realtime.zmq_transport import TrackerReceive
from igris_pyroki.result import UpperBodyIKResult
from igris_pyroki.robot.types import LowStateSnapshot


class _IK(Protocol):
    def reset(self, configuration: RobotConfiguration) -> None: ...
    def default_configuration(self) -> RobotConfiguration: ...
    def warmup(self, configuration: RobotConfiguration) -> None: ...
    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses: ...
    def solve(
        self, configuration: RobotConfiguration, targets: UpperBodyPoses
    ) -> UpperBodyIKResult: ...


class _Recorder(Protocol):
    def record_tracker(self, receive: TrackerReceive) -> None: ...
    def record_ik(self, sample: TrackerSample, result: UpperBodyIKResult) -> None: ...
    def record_generated(self, target: GeneratedTarget) -> None: ...
    def close(self, summary: dict[str, object]) -> object: ...


@dataclass(frozen=True)
class VRTeleopConfig:
    source_stale_ns: int = 50_000_000
    source_timeout_ns: int = 150_000_000
    target_rate_hz: float = 100.0

    def __post_init__(self) -> None:
        for name in ("source_stale_ns", "source_timeout_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.source_timeout_ns <= self.source_stale_ns:
            raise ValueError("source_timeout_ns must exceed source_stale_ns")
        rate = float(self.target_rate_hz)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("target_rate_hz must be finite and positive")
        object.__setattr__(self, "target_rate_hz", rate)


class VRTeleopState(str, Enum):
    WAITING_FOR_ROBOT_HOME = "WAITING_FOR_ROBOT_HOME"
    HOME_READY = "HOME_READY"
    ROBOT_NEUTRAL_CAPTURED = "ROBOT_NEUTRAL_CAPTURED"
    WAITING_FOR_TRACKERS = "WAITING_FOR_TRACKERS"
    VR_NEUTRAL_CAPTURING = "VR_NEUTRAL_CAPTURING"
    PREVIEW_READY = "PREVIEW_READY"
    PREVIEW_RUNNING = "PREVIEW_RUNNING"
    VR_FAULT_LOCKED = "VR_FAULT_LOCKED"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class VRTeleopStatus:
    state: VRTeleopState
    blockers: tuple[str, ...]
    fault_reason: str | None
    robot_home_state: HomeState
    tracker_summary: str
    vr_capture_complete: bool
    diagnostic_text: str
    latest_lowstate: LowStateSnapshot | None
    latest_ik: UpperBodyIKResult | None
    latest_generated: GeneratedTarget | None


class ReadOnlyVRTeleopSession:
    """Calibration and visualization-only session with no command transport API."""

    def __init__(
        self,
        ik: _IK,
        mounts: MountConfiguration,
        *,
        config: VRTeleopConfig | None = None,
        home_detector: RobotHomeDetector | None = None,
        mapper_config: NeutralMapperConfig | None = None,
        target_generator: StreamingTargetGenerator | None = None,
        recorder: _Recorder | None = None,
        ik_session_factory: Callable[..., object] = RealtimeIKSession,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        run_target_thread: bool = True,
    ) -> None:
        for name in ("reset", "default_configuration", "warmup", "forward", "solve"):
            if not callable(getattr(ik, name, None)):
                raise ValueError(f"ik must provide {name}()")
        if not isinstance(mounts, MountConfiguration):
            raise ValueError("mounts must be a MountConfiguration")
        if not callable(ik_session_factory) or not callable(clock_ns):
            raise ValueError("session factory and clock must be callable")
        self.ik = ik
        self.mounts = mounts
        self.config = config or VRTeleopConfig()
        self.home_detector = home_detector or RobotHomeDetector()
        self.mapper_config = mapper_config or NeutralMapperConfig()
        self.target_generator = target_generator or StreamingTargetGenerator(
            TargetGeneratorConfig(
                rate_hz=self.config.target_rate_hz,
                source_stale_s=self.config.source_stale_ns / 1.0e9,
            )
        )
        self.recorder = recorder
        self._ik_session_factory = ik_session_factory
        self._clock_ns = clock_ns
        self._run_target_thread = bool(run_target_thread)
        self._lock = Lock()
        self._target_stop = Event()
        self._target_thread: Thread | None = None
        self._state = VRTeleopState.WAITING_FOR_ROBOT_HOME
        self._started = False
        self._closed = False
        self._fault_reason: str | None = None
        self._diagnostic_text = "not solved"
        self._latest_lowstate: LowStateSnapshot | None = None
        self._latest_ik: UpperBodyIKResult | None = None
        self._latest_generated: GeneratedTarget | None = None
        self._robot_neutral: RobotConfiguration | None = None
        self.mapper: NeutralMapper | None = None
        self.ik_session: object | None = None
        self._ik_started = False
        self._neutral_packets: list = []
        self._vr_capture_complete = False
        self._last_tracker_ns: int | None = None
        self._last_tracker_sequence: int | None = None
        self._last_tracker_session: str | None = None
        self._tracker_summary = "no tracker packets"
        self._latest_tracker_receive: TrackerReceive | None = None
        self._pending_timing: dict[int, tuple[int, int]] = {}
        self._rejections: dict[str, int] = {}
        self._target_epoch_ns: int | None = None

    def start(self) -> None:
        with self._lock:
            if self._started:
                raise RuntimeError("VR teleop session already started")
            if self._closed:
                raise RuntimeError("VR teleop session is closed")
            self._started = True

    def on_lowstate(self, state: LowStateSnapshot) -> None:
        status = self.home_detector.observe(state)
        with self._lock:
            self._require_started()
            if self._closed:
                return
            self._latest_lowstate = state
            if self._robot_neutral is None:
                self._state = (
                    VRTeleopState.HOME_READY
                    if status.state is HomeState.HOME_READY
                    else VRTeleopState.WAITING_FOR_ROBOT_HOME
                )
            elif status.state in (HomeState.NOT_HOME, HomeState.HOME_MOVING):
                self._lock_fault("robot_left_home", invalidate_neutral=True)

    def capture_robot_neutral(self) -> RobotConfiguration:
        with self._lock:
            self._require_started()
            if self._state is not VRTeleopState.HOME_READY:
                raise RuntimeError("robot Home is not ready for capture")
        neutral = self.home_detector.capture()
        self.ik.reset(neutral)
        targets = self.ik.forward(neutral)
        mapper = NeutralMapper(
            self.mounts,
            neutral,
            targets,
            config=self.mapper_config,
        )
        now = self._clock_ns()
        self.target_generator.reset(neutral, now_ns=now)
        worker = self._ik_session_factory(
            self.ik,
            on_result=self._on_ik_success,
            on_processed=self._on_ik_processed,
            clock_ns=self._clock_ns,
        )
        with self._lock:
            self._robot_neutral = neutral
            self.mapper = mapper
            self.ik_session = worker
            self._target_epoch_ns = now
            self._state = VRTeleopState.WAITING_FOR_TRACKERS
        if self._run_target_thread:
            self._start_target_loop()
        return neutral

    def on_tracker_receive(self, receive: TrackerReceive) -> None:
        if not isinstance(receive, TrackerReceive):
            raise ValueError("receive must be a TrackerReceive")
        sample: TrackerSample | None = None
        with self._lock:
            self._require_started()
            if self._closed or self._state is VRTeleopState.VR_FAULT_LOCKED:
                return
            if self.recorder is not None:
                self.recorder.record_tracker(receive)
            packet = receive.packet
            if receive.session_changed or (
                self._last_tracker_session is not None
                and packet.session_id != self._last_tracker_session
            ):
                self._lock_fault("tracker_session_changed", invalidate_neutral=True)
                return
            if (
                self._last_tracker_sequence is not None
                and packet.sequence <= self._last_tracker_sequence
            ):
                self._diagnostic_text = "reverse_sequence"
                self._record_rejection(("reverse_sequence",))
                return
            self._last_tracker_session = packet.session_id
            self._last_tracker_sequence = packet.sequence
            self._last_tracker_ns = receive.received_at_ns
            self._latest_tracker_receive = receive
            valid_count = sum(value.valid for value in packet.trackers)
            self._tracker_summary = (
                f"session={packet.session_id} sequence={packet.sequence} "
                f"valid={valid_count}/3"
            )
            if self._state in (
                VRTeleopState.WAITING_FOR_TRACKERS,
                VRTeleopState.VR_NEUTRAL_CAPTURING,
            ):
                self._state = VRTeleopState.VR_NEUTRAL_CAPTURING
                self._neutral_packets.append(packet)
                return
            if self._state is not VRTeleopState.PREVIEW_RUNNING:
                return
            assert self.mapper is not None and self._robot_neutral is not None
            mapped = self.mapper.map(packet)
            record_mapper = getattr(self.recorder, "record_mapper", None)
            if callable(record_mapper):
                record_mapper(
                    sequence=packet.sequence,
                    accepted=mapped.accepted,
                    reasons=mapped.reasons,
                )
            if not mapped.accepted:
                self._diagnostic_text = ",".join(mapped.reasons)
                self._record_rejection(mapped.reasons)
                if "tracker_serial_mismatch" in mapped.reasons:
                    self._lock_fault("tracker_serial_mismatch", invalidate_neutral=True)
                else:
                    self._freeze_target_locked()
                return
            now = self._clock_ns()
            lower_age = receive.bridge_age_ns + max(0, now - receive.received_at_ns)
            if lower_age > self.config.source_stale_ns:
                self._diagnostic_text = "source_stale"
                self._record_rejection(("source_stale",))
                self._freeze_target_locked()
                return
            self._pending_timing[packet.sequence] = (
                receive.received_at_ns,
                receive.bridge_age_ns,
            )
            sample = TrackerSample(
                sequence=packet.sequence,
                captured_at_s=receive.received_at_ns / 1.0e9,
                motion_time_s=packet.source_timestamp_ns / 1.0e9,
                targets=mapped.targets,
                reference=self._robot_neutral,
            )
        if sample is not None:
            assert self.ik_session is not None
            self.ik_session.publish(sample)

    def begin_vr_neutral_capture(self) -> None:
        with self._lock:
            if self._state not in (
                VRTeleopState.WAITING_FOR_TRACKERS,
                VRTeleopState.VR_NEUTRAL_CAPTURING,
            ):
                raise RuntimeError("robot neutral must be captured first")
            self._neutral_packets.clear()
            self._state = VRTeleopState.VR_NEUTRAL_CAPTURING
            self._vr_capture_complete = False

    def vr_capture_progress(self) -> float:
        with self._lock:
            if len(self._neutral_packets) < 2:
                return 0.0
            duration_ns = (
                self._neutral_packets[-1].source_timestamp_ns
                - self._neutral_packets[0].source_timestamp_ns
            )
            required_ns = self.mapper_config.capture_duration_s * 1.0e9
            return float(min(1.0, max(0.0, duration_ns / required_ns)))

    def latest_tracker_receive(self) -> TrackerReceive | None:
        with self._lock:
            return self._latest_tracker_receive

    def capture_vr_neutral(self) -> None:
        with self._lock:
            if self._state is not VRTeleopState.VR_NEUTRAL_CAPTURING:
                raise RuntimeError("VR neutral capture is not in progress")
            packets = tuple(self._neutral_packets)
            mapper = self.mapper
        assert mapper is not None
        mapper.capture(packets)
        with self._lock:
            self._vr_capture_complete = True
            self._state = VRTeleopState.PREVIEW_READY
            self._diagnostic_text = "ready"

    def start_preview(self) -> None:
        with self._lock:
            if self._state is not VRTeleopState.PREVIEW_READY:
                raise RuntimeError("preview is not ready")
            worker = self.ik_session
        assert worker is not None
        worker.start()
        with self._lock:
            self._ik_started = True
            self._state = VRTeleopState.PREVIEW_RUNNING

    def reset_calibration(self) -> None:
        with self._lock:
            self._require_started()
            if self._closed:
                raise RuntimeError("VR teleop session is closed")
            self._target_stop.set()
            target_thread = self._target_thread
            worker = self.ik_session if self._ik_started else None
        if target_thread is not None and target_thread.is_alive():
            target_thread.join(timeout=2.0)
            if target_thread.is_alive():
                raise RuntimeError("target generator thread did not stop")
        if worker is not None:
            worker.close()
            worker.join(timeout=2.0)
        with self._lock:
            self.home_detector = RobotHomeDetector(self.home_detector.config)
            self._target_stop = Event()
            self._target_thread = None
            self._target_epoch_ns = None
            self._robot_neutral = None
            self.mapper = None
            self.ik_session = None
            self._ik_started = False
            self._neutral_packets.clear()
            self._vr_capture_complete = False
            self._last_tracker_ns = None
            self._last_tracker_sequence = None
            self._last_tracker_session = None
            self._latest_tracker_receive = None
            self._latest_ik = None
            self._latest_generated = None
            self._pending_timing.clear()
            self._fault_reason = None
            self._diagnostic_text = "robot and VR neutral required"
            self._tracker_summary = "no tracker packets"
            self._state = VRTeleopState.WAITING_FOR_ROBOT_HOME

    def _on_ik_processed(
        self,
        sample: TrackerSample,
        result: UpperBodyIKResult,
    ) -> None:
        if self.recorder is not None:
            self.recorder.record_ik(sample, result)
        with self._lock:
            self._latest_ik = result
            if not result.success:
                self._pending_timing.pop(sample.sequence, None)
                self._diagnostic_text = ",".join(result.reasons) or "ik_failed"
                self._record_rejection(result.reasons or ("ik_failed",))
                self._freeze_target_locked()

    def _on_ik_success(
        self,
        sample: TrackerSample,
        result: UpperBodyIKResult,
    ) -> None:
        with self._lock:
            if self._state is not VRTeleopState.PREVIEW_RUNNING:
                return
            timing = self._pending_timing.pop(sample.sequence, None)
            if timing is None:
                self._diagnostic_text = "missing_receive_timing"
                return
            received_at_ns, bridge_age_ns = timing
            now = max(self._clock_ns(), received_at_ns)
            self.target_generator.accept(
                sequence=sample.sequence,
                received_at_ns=received_at_ns,
                bridge_age_ns=bridge_age_ns,
                goal=result.configuration,
                now_ns=now,
            )
            self._diagnostic_text = "ready"

    def _record_rejection(self, reasons: tuple[str, ...]) -> None:
        for reason in reasons:
            self._rejections[reason] = self._rejections.get(reason, 0) + 1

    def _freeze_target_locked(self) -> None:
        if self._robot_neutral is None:
            return
        if self._latest_generated is None:
            configuration = self._robot_neutral
            now = self._target_epoch_ns
        else:
            configuration = self._latest_generated.configuration
            now = self._latest_generated.generated_at_ns
        if now is not None:
            self.target_generator.reset(configuration, now_ns=now)

    def tick(self, *, now_ns: int) -> GeneratedTarget:
        generated = self.target_generator.step(now_ns=now_ns)
        if self.recorder is not None:
            self.recorder.record_generated(generated)
        with self._lock:
            self._latest_generated = generated
        return generated

    def _start_target_loop(self) -> None:
        with self._lock:
            if self._target_thread is not None:
                return
            self._target_thread = Thread(
                target=self._target_loop,
                name="igris-vr-target-generator",
                daemon=False,
            )
            thread = self._target_thread
        thread.start()

    def _target_loop(self) -> None:
        assert self._target_epoch_ns is not None
        period_ns = int(1.0e9 / self.config.target_rate_hz)
        deadline_ns = self._target_epoch_ns + period_ns
        while not self._target_stop.is_set():
            remaining_s = (deadline_ns - self._clock_ns()) / 1.0e9
            if remaining_s > 0.0 and self._target_stop.wait(remaining_s):
                return
            try:
                self.tick(now_ns=deadline_ns)
            except RuntimeError:
                return
            deadline_ns += period_ns

    def poll(self, *, now_ns: int | None = None) -> None:
        now = self._clock_ns() if now_ns is None else now_ns
        if isinstance(now, bool) or not isinstance(now, int) or now < 0:
            raise ValueError("now_ns must be a non-negative integer")
        with self._lock:
            if (
                self._state is VRTeleopState.PREVIEW_RUNNING
                and self._last_tracker_ns is not None
                and now - self._last_tracker_ns >= self.config.source_timeout_ns
            ):
                self._lock_fault("tracker_timeout", invalidate_neutral=False)

    def _lock_fault(self, reason: str, *, invalidate_neutral: bool) -> None:
        self._fault_reason = reason
        self._diagnostic_text = reason
        self._state = VRTeleopState.VR_FAULT_LOCKED
        self._record_rejection((reason,))
        if invalidate_neutral:
            self._vr_capture_complete = False
        self._freeze_target_locked()

    def _require_started(self) -> None:
        if not self._started:
            raise RuntimeError("VR teleop session has not started")

    def status(self) -> VRTeleopStatus:
        with self._lock:
            if self._state is VRTeleopState.WAITING_FOR_ROBOT_HOME:
                blockers = ("robot_home_not_ready",)
            elif self._state in (
                VRTeleopState.ROBOT_NEUTRAL_CAPTURED,
                VRTeleopState.WAITING_FOR_TRACKERS,
                VRTeleopState.VR_NEUTRAL_CAPTURING,
            ):
                blockers = ("vr_neutral_not_captured",)
            elif self._state is VRTeleopState.VR_FAULT_LOCKED:
                blockers = (self._fault_reason or "vr_fault",)
            elif self._state is VRTeleopState.CLOSED:
                blockers = ("closed",)
            else:
                blockers = ()
            return VRTeleopStatus(
                state=self._state,
                blockers=blockers,
                fault_reason=self._fault_reason,
                robot_home_state=self.home_detector.status().state,
                tracker_summary=self._tracker_summary,
                vr_capture_complete=self._vr_capture_complete,
                diagnostic_text=self._diagnostic_text,
                latest_lowstate=self._latest_lowstate,
                latest_ik=self._latest_ik,
                latest_generated=self._latest_generated,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._state = VRTeleopState.CLOSED
            self._target_stop.set()
            target_thread = self._target_thread
            worker = self.ik_session if self._ik_started else None
        if target_thread is not None and target_thread.is_alive():
            target_thread.join(timeout=2.0)
            if target_thread.is_alive():
                raise RuntimeError("target generator thread did not stop")
        if worker is not None:
            worker.close()
            worker.join(timeout=2.0)
        if self.recorder is not None:
            self.recorder.close(
                {
                    "fault_reason": self._fault_reason,
                    "mount_version": self.mounts.version,
                    "robot_neutral_q": (
                        None
                        if self._robot_neutral is None
                        else self._robot_neutral.q_sdk.tolist()
                    ),
                    "rejection_counts": dict(self._rejections),
                    "lowcmd_published": False,
                }
            )
