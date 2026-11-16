"""Shared DDS transport lifecycle and telemetry helpers.

The concrete transport lives in :mod:`igris_core.transport.cyclone.backend`.  This
module contains only SDK-neutral state conversion, observation gates,
recording, and LowCmd ownership lifecycle.  It intentionally has no vendor
runtime import.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
import uuid

from ..core.backend import BackendCapabilities, ExecutionProfile
from ..io.recording import JsonlRecorder


def _value(obj, name, default=None):
    """Read generated-message getter methods and plain test attributes."""

    if obj is None:
        return default
    value = getattr(obj, name, default)
    return value() if callable(value) else value


def _enum_name(value):
    name = getattr(value, "name", None)
    if name:
        return str(name)
    return str(value)


def _copy_vector(values):
    if values is None:
        return None
    try:
        return [float(item) for item in values]
    except (TypeError, ValueError):
        return None


_MISSING = object()


def _optional_value(obj, *names):
    """Return the first message field that exists, without inventing a default."""

    if obj is None:
        return None
    for name in names:
        value = getattr(obj, name, _MISSING)
        if value is _MISSING:
            continue
        try:
            return value() if callable(value) else value
        except (TypeError, RuntimeError):
            return None
    return None


def _set_optional_frame_id(header, frame):
    """Set the local writer marker on generated DDS headers when available."""

    setter = getattr(header, "frame_id", None)
    if setter is None:
        return False
    if callable(setter):
        try:
            setter(frame)
        except (TypeError, ValueError):
            encoded = list(frame[:255])
            setter(encoded + ["\x00"] * (256 - len(encoded)))
        return True
    try:
        setattr(header, "frame_id", frame)
    except (AttributeError, TypeError):
        return False
    return True


def _number(value, *, integer=False):
    if value is None:
        return None
    try:
        return int(value) if integer else float(value)
    except (TypeError, ValueError, OverflowError):
        enum_value = getattr(value, "value", None)
        if enum_value is None:
            return None
        try:
            return int(enum_value) if integer else float(enum_value)
        except (TypeError, ValueError, OverflowError):
            return None


def _frame_text(value):
    """Normalise a string or a fixed ``char[256]`` array to plain text."""

    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        try:
            value = "".join(str(item) for item in value)
        except TypeError:
            return str(value)
    return str(value).split("\x00", 1)[0]


def _source_header(message):
    header = _optional_value(message, "header")
    if header is None:
        return None
    sec = _number(_optional_value(header, "sec"), integer=True)
    nanosec = _number(_optional_value(header, "nanosec"), integer=True)
    stamp = None
    if sec is not None or nanosec is not None:
        stamp = {"sec": sec, "nanosec": nanosec}
    frame = _optional_value(header, "frame_id")
    return {
        "sequence": _number(_optional_value(header, "seq"), integer=True),
        "timestamp": stamp,
        "frame_id": _frame_text(frame),
    }


def _state_items(message, name):
    value = _optional_value(message, name)
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _lowstate_data(message, *, include_joint_temperature=False):
    motors = []
    for index, item in enumerate(_state_items(message, "motor_state")):
        motors.append(
            {
                "index": index,
                "id": _number(_optional_value(item, "id"), integer=True),
                "q": _number(_optional_value(item, "q")),
                "dq": _number(_optional_value(item, "dq")),
                "tau_est": _number(
                    _optional_value(item, "tau_est", "tau_estimate")
                ),
                "temperature": _number(
                    _optional_value(item, "temperature", "temp")
                ),
                "status_bits": _number(
                    _optional_value(item, "status_bits", "status"), integer=True
                ),
            }
        )
    joints = []
    for index, item in enumerate(_state_items(message, "joint_state")):
        joints.append(
            {
                "index": index,
                "id": _number(_optional_value(item, "id"), integer=True),
                "q": _number(_optional_value(item, "q")),
                "dq": _number(_optional_value(item, "dq")),
                "tau_est": _number(_optional_value(item, "tau_est", "tau_estimate")),
                "status_bits": _number(
                    _optional_value(item, "status_bits", "status"), integer=True
                ),
            }
        )
        if include_joint_temperature:
            joints[-1]["temperature"] = _number(_optional_value(item, "temperature", "temp"))
    return {"motor_states": motors, "joint_states": joints}


def _lowcmd_data(message):
    motors = _state_items(message, "motors")
    command = {name: [] for name in ("q", "dq", "tau", "kp", "kd")}
    ids = []
    for item in motors:
        ids.append(_number(_optional_value(item, "id"), integer=True))
        for name in command:
            command[name].append(_number(_optional_value(item, name)))
    modes = _optional_value(message, "kinematic_modes")
    if modes is None:
        mode_values = None
    else:
        try:
            mode_values = [_number(value, integer=True) for value in modes]
        except TypeError:
            mode_values = None
    command["kinematic_modes"] = mode_values
    command["motor_ids"] = ids
    return {"command": command}


class DdsBackendBase:
    """SDK-neutral base for the direct CycloneDDS backend.

    The optional controller WebSocket remains a read-only source for fields
    that are not present in the public DDS messages.  Without it, motion
    preparation refuses unknown safety fields instead of guessing them.
    """

    def __init__(
        self,
        *,
        namespace: str = "igris_c_IG17",
        domain_id: int = 0,
        cyclonedds_xml: str | os.PathLike[str] | None = None,
        status_url: str | None = None,
        service_timeout_ms: int = 5000,
        stale_after_s: float = 0.25,
        lowstate_stale_policy: str = "fault",
        lowstate_disconnect_after_s: float = 2.0,
        robotstate_stale_after_s: float | None = None,
        status_stale_after_s: float | None = None,
        writer_quiet_s: float = 3.0,
        record_path: str | os.PathLike[str] | None = None,
        record_metadata: dict | None = None,
        record_queue_size: int = 4096,
    ) -> None:
        self.capabilities = BackendCapabilities(ExecutionProfile.REAL)
        self.namespace = str(namespace).strip("/")
        if type(domain_id) is not int:
            raise TypeError("domain_id must be an integer")
        self.domain_id = domain_id
        self.cyclonedds_xml = None if cyclonedds_xml is None else Path(cyclonedds_xml)
        self.status_url = status_url
        if type(service_timeout_ms) is not int:
            raise TypeError("service_timeout_ms must be an integer")
        self.service_timeout_ms = service_timeout_ms
        self.stale_after_s = float(stale_after_s)
        if lowstate_stale_policy not in ("fault", "warn"):
            raise ValueError("lowstate_stale_policy must be fault or warn")
        self.lowstate_stale_policy = lowstate_stale_policy
        self.lowstate_disconnect_after_s=float(lowstate_disconnect_after_s)
        if (not math.isfinite(self.lowstate_disconnect_after_s) or
                (lowstate_stale_policy=='warn' and self.lowstate_disconnect_after_s<=self.stale_after_s)):
            raise ValueError('lowstate_disconnect_after_s must exceed stale_after_s and be finite')
        self._last_lowstate_warning_at = None
        self.robotstate_stale_after_s = self.stale_after_s if robotstate_stale_after_s is None else float(robotstate_stale_after_s)
        if not math.isfinite(self.robotstate_stale_after_s) or self.robotstate_stale_after_s <= 0:
            raise ValueError("robotstate_stale_after_s must be a positive finite number")
        self.status_stale_after_s = self.stale_after_s if status_stale_after_s is None else float(status_stale_after_s)
        if not math.isfinite(self.status_stale_after_s) or self.status_stale_after_s <= 0:
            raise ValueError("status_stale_after_s must be a positive finite number")
        self.writer_quiet_s = float(writer_quiet_s)
        if (
            not self.namespace.startswith("igris_c_")
            or len(self.namespace) <= len("igris_c_")
            or any(char.isspace() for char in self.namespace)
        ):
            raise ValueError("namespace must be igris_c_<robot_id>")
        if not 0 <= self.domain_id <= 232:
            raise ValueError("domain_id must be in the range 0..232")
        if self.service_timeout_ms <= 0:
            raise ValueError("service_timeout_ms must be positive")
        if not math.isfinite(self.stale_after_s) or self.stale_after_s <= 0:
            raise ValueError("stale_after_s must be a positive finite number")
        if not math.isfinite(self.writer_quiet_s) or self.writer_quiet_s < 0:
            raise ValueError("writer_quiet_s must be a non-negative finite number")
        if record_metadata is not None and not isinstance(record_metadata, dict):
            raise TypeError("record_metadata must be a dictionary")
        self._recorder = None
        self._recording_final_health = None
        if record_path is not None:
            self._recorder = JsonlRecorder(
                record_path,
                metadata={
                    **copy.deepcopy(record_metadata or {}),
                    "namespace": self.namespace,
                    "domain_id": self.domain_id,
                },
                queue_size=record_queue_size,
            )

        self.channel = None
        self.client = None
        self._types_ready = False
        self._connected = False
        self._connected_at = None

        self._lock = threading.RLock()
        self._low = self._robot = None
        self._low_at = self._robot_at = None
        self.load_observation_enabled = False
        self._low_receive_ns = None
        self._low_header = self._robot_header = None
        # Receipt and accepted-state freshness are deliberately separate.
        # These counters are observational; they never relax a safety gate.
        self._lowstate_callback_count = 0
        self._lowstate_accepted_count = 0
        self._lowstate_duplicate_count = 0
        self._lowstate_callback_at = None
        self._lowstate_received_header = None
        self._low_since = None
        self._walk_standby_since = None
        self._walk_low_since = None
        self._web = None
        self._web_at = None
        self._status_error = None
        self._stop = threading.Event()
        self._web_thread = None

        self._lowstate_sub = None
        self._robotstate_sub = None
        self._lowcmd_sub = None
        self._pub = None
        self._owner = None
        self._frame = "igris-core-" + uuid.uuid4().hex
        self._seq = 0
        self._writer_at = None
        self._external_lowcmd = None
        self._external_lowcmd_at = None
        self._last_response = None

    # ------------------------------------------------------------------
    # Connection and telemetry
    # ------------------------------------------------------------------

    def clock(self) -> float:
        return time.monotonic()

    def sleep_until(self, deadline: float) -> None:
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.002))

    def _prepare_environment(self) -> None:
        if self.cyclonedds_xml is None:
            return
        try:
            data = self.cyclonedds_xml.read_bytes()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"CycloneDDS XML을 찾을 수 없습니다: {self.cyclonedds_xml}"
            ) from exc
        # The XML is intentionally not rewritten by this package.
        if not data.strip():
            raise ValueError("CycloneDDS XML이 비어 있습니다")
        # CycloneDDS accepts a literal ``file://`` path here, but does not
        # decode percent-escaped path components consistently.  In particular,
        # ``Path.as_uri()`` turns the workspace's ``Robot Agent`` directory
        # into ``Robot%20Agent``, making participant creation fail before any
        # DDS reader or writer exists.  Keep the resolved filesystem path
        # literal so XML files under paths containing spaces work as expected.
        os.environ["CYCLONEDDS_URI"] = f"file://{self.cyclonedds_xml.resolve()}"

    def _wait_transport_fresh(self, timeout: float) -> None:
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            if self._transport_fresh():
                return
            time.sleep(0.02)
        if self._status_error is not None:
            raise RuntimeError(f"상태 WebSocket 오류: {self._status_error}")
        raise RuntimeError("LowState/RobotState telemetry connection timeout")

    def _transport_fresh(self) -> bool:
        with self._lock:
            # Sample time under the same lock as callback timestamps.
            now = self.clock()
            stamps = [(self._low_at, self.stale_after_s), (self._robot_at, self.robotstate_stale_after_s)]
            if self.status_url:
                stamps.append((self._web_at, self.status_stale_after_s))
            return all(
                stamp is not None and 0 <= now - stamp <= limit
                for stamp, limit in stamps
            )

    @staticmethod
    def _header_key(message):
        header = _value(message, "header")
        if header is None:
            return None
        return (
            int(_value(header, "seq", 0)),
            int(_value(header, "sec", 0)),
            int(_value(header, "nanosec", 0)),
        )

    def _on_lowstate(self, message) -> None:
        self._lowstate_callback_count += 1
        self._lowstate_callback_at = self.clock()
        load_receive_ns = time.monotonic_ns() if self.load_observation_enabled else None
        if self._recorder is not None:
            received_ns = time.monotonic_ns()
            try:
                self._recorder.record(
                    {
                        "record_type": "sample",
                        "stream": "lowstate",
                        "source": "dds_callback",
                        "source_header": _source_header(message),
                        "host_receive_monotonic_ns": received_ns,
                        "data": _lowstate_data(message),
                    }
                )
            except Exception as exc:
                self._recorder.note_capture_error(exc)
        key = self._header_key(message)
        self._lowstate_received_header = key
        with self._lock:
            if key is not None and key == self._low_header:
                self._lowstate_duplicate_count += 1
                return
            self._lowstate_accepted_count += 1
            self._low_header = key
            self._low = message
            self._low_at = self.clock()
            self._low_receive_ns = load_receive_ns

    def _on_robotstate(self, message) -> None:
        if self._recorder is not None:
            received_ns = time.monotonic_ns()
            try:
                self._recorder.record(
                    {
                        "record_type": "sample",
                        "stream": "robotstate",
                        "source": "dds_callback",
                        "source_header": _source_header(message),
                        "host_receive_monotonic_ns": received_ns,
                        "data": {
                            "state": (
                                None
                                if _optional_value(message, "state") is None
                                else _enum_name(_optional_value(message, "state"))
                            ),
                            "environment": (
                                None
                                if _optional_value(message, "environment") is None
                                else _enum_name(
                                    _optional_value(message, "environment")
                                )
                            ),
                        },
                    }
                )
            except Exception as exc:
                self._recorder.note_capture_error(exc)
        key = self._header_key(message)
        with self._lock:
            if key is not None and key == self._robot_header:
                return
            self._robot_header = key
            self._robot = message
            self._robot_at = self.clock()
            mode = _enum_name(_value(message, "state"))
            if mode == "ROBOT_STATE_LOW":
                if self._low_since is None:
                    self._low_since = self._robot_at
            else:
                self._low_since = None
            if mode == "ROBOT_STATE_WALK_HIGH_MOTION_STANDBY":
                if self._walk_standby_since is None:
                    self._walk_standby_since = self._robot_at
            else:
                self._walk_standby_since = None
            if mode == "ROBOT_STATE_WALK_LOW":
                if self._walk_low_since is None:
                    self._walk_low_since = self._robot_at
            else:
                self._walk_low_since = None

    def _on_lowcmd(self, message) -> None:
        received_ns = (
            time.monotonic_ns() if self._recorder is not None else None
        )
        frame = _frame_text(_value(_value(message, "header"), "frame_id", ""))
        if self._recorder is not None:
            try:
                self._recorder.record(
                    {
                        "record_type": "sample",
                        "stream": "lowcmd_in",
                        "source": "dds_callback",
                        "source_header": _source_header(message),
                        "host_receive_monotonic_ns": received_ns,
                        "is_local_frame": frame == self._frame,
                        "data": _lowcmd_data(message),
                    }
                )
            except Exception as exc:
                self._recorder.note_capture_error(exc)
        if frame == self._frame:
            return
        with self._lock:
            self._writer_at = self.clock()
            data = _lowcmd_data(message).get("command")
            if isinstance(data, dict):
                self._external_lowcmd = copy.deepcopy(data)
                self._external_lowcmd_at = self._writer_at

    def _run_status_loop(self) -> None:
        try:
            asyncio.run(self._status_loop())
        except BaseException as exc:  # surfaced through snapshot/connect
            with self._lock:
                self._status_error = str(exc)

    async def _status_loop(self) -> None:
        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError(
                "status_url을 사용하려면 websockets를 설치하세요."
            ) from exc

        while not self._stop.is_set():
            try:
                async with websockets.connect(self.status_url, open_timeout=3) as socket:
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(socket.recv(), 0.5)
                        except asyncio.TimeoutError:
                            continue
                        value = json.loads(raw)
                        if value.get("type") == "telemetry":
                            with self._lock:
                                self._web = value
                                self._web_at = self.clock()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                with self._lock:
                    self._status_error = str(exc)
                await asyncio.sleep(0.2)

    # ------------------------------------------------------------------
    # Snapshot and gates
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            # A callback may run while we wait for this lock. Reading time
            # before acquiring it can make newly received data look future-dated.
            now = self.clock()
            low, robot, web = self._low, self._robot, copy.deepcopy(self._web)
            low_at, robot_at, web_at = self._low_at, self._robot_at, self._web_at
            low_receive_ns = self._low_receive_ns
            writer_at, low_since = self._writer_at, self._low_since
            external_lowcmd = copy.deepcopy(self._external_lowcmd)
            external_lowcmd_at = self._external_lowcmd_at
            lowstate_diagnostics = {
                "callback_count": self._lowstate_callback_count,
                "accepted_count": self._lowstate_accepted_count,
                "duplicate_header_count": self._lowstate_duplicate_count,
                "callback_age_s": (
                    None if self._lowstate_callback_at is None
                    else now - self._lowstate_callback_at
                ),
                "last_received_header": self._lowstate_received_header,
                "last_accepted_header": self._low_header,
            }

        reader_diagnostics = getattr(self._lowstate_sub, "diagnostics", None)
        if callable(reader_diagnostics):
            try:
                lowstate_diagnostics["reader"] = reader_diagnostics()
            except Exception as exc:
                # A diagnostic failure must not replace the original guard.
                lowstate_diagnostics["reader"] = {"diagnostic_error": str(exc)}

        low_age = None if low_at is None else now - low_at
        robot_age = None if robot_at is None else now - robot_at
        web_age = None if web_at is None else now - web_at
        status = (web or {}).get("status", {})
        robot_diag = (web or {}).get("robot", {})
        command = (web or {}).get("command", {})

        raw_mode = _enum_name(_value(robot, "state")) if robot is not None else None
        mode = raw_mode.removeprefix("ROBOT_STATE_") if raw_mode else None
        environment = _value(robot, "environment")
        environment_name = _enum_name(environment) if environment is not None else None
        motor_q = motor_dq = joint_q = joint_dq = imu_quaternion = None
        if low is not None:
            motors = _value(low, "motor_state", []) or []
            motor_q = [_value(item, "q", 0.0) for item in motors]
            motor_dq = [_value(item, "dq", 0.0) for item in motors]
            joints = _value(low, "joint_state", []) or []
            joint_q = [_value(item, "q", 0.0) for item in joints]
            joint_dq = [_value(item, "dq", 0.0) for item in joints]
            imu = _value(low, "imu_state")
            imu_quaternion = _copy_vector(_value(imu, "quaternion"))

        web_fresh = (web_age is not None and 0 <= web_age <= self.status_stale_after_s)
        fresh = (
            low_age is not None
            and robot_age is not None
            and 0 <= low_age <= self.stale_after_s
            and 0 <= robot_age <= self.robotstate_stale_after_s
            and (not self.status_url or web_fresh)
        )
        lowstate_stale_warning_only = (
            self.lowstate_stale_policy == "warn"
            and low is not None
            and low_age is not None and self.stale_after_s < low_age <= self.lowstate_disconnect_after_s
            and robot_age is not None and 0 <= robot_age <= self.robotstate_stale_after_s
            and (not self.status_url or web_fresh)
            and joint_q is not None and len(joint_q) == 31
            and all(math.isfinite(q) for q in joint_q)
        )
        telemetry_warning = None
        if lowstate_stale_warning_only:
            telemetry_warning = (
                f"LowState stale: {low_age:.3f}s > {self.stale_after_s:.3f}s; "
                "warning-only policy, continuing with last received state"
            )
            with self._lock:
                log_warning = (self._last_lowstate_warning_at is None
                               or now - self._last_lowstate_warning_at >= 1.0)
                if log_warning:
                    self._last_lowstate_warning_at = now
            if log_warning:
                logging.getLogger(__name__).warning(telemetry_warning)
        if self.status_url:
            real = (
                environment_name == "ROBOT_ENV_REAL"
                and web.get("source") == "real"
            )
        else:
            real = environment_name == "ROBOT_ENV_REAL"

        initialized = status.get("initialized") if self.status_url else None
        torque_on = status.get("torqueOn") if self.status_url else None
        estop = status.get("estop") if self.status_url else None
        input_hz = (robot_diag.get("inputHz") or {}).get("lowcmd")
        home_progress = robot_diag.get("motionProgress")
        need_to_go_home = robot_diag.get("needToGoHome")
        low_ready = (
            mode == "LOW"
            and low_since is not None
            and now - low_since >= 2.0
        )
        with self._lock:
            walk_low_since = self._walk_low_since
        walk_low_ready = (
            mode == "WALK_LOW"
            and walk_low_since is not None
            and now - walk_low_since >= 2.0
        )

        load_observation = {}
        if self.load_observation_enabled:
            # The exact LowState captured above, never a second/latest snapshot.
            # Observation failures must not change control snapshot semantics.
            try:
                load_observation["load_observation"] = dict(
                    source="raw_dds_lowstate", snapshot_monotonic_s=now,
                    receive_monotonic_s=low_at,
                    host_receive_monotonic_ns=low_receive_ns,
                    age_at_snapshot_s=low_age, source_header=_source_header(low),
                    **_lowstate_data(low, include_joint_temperature=True))
            except Exception as exc:
                load_observation["load_observation"] = dict(capture_error=type(exc).__name__)
        return {
            **load_observation,
            "profile": self.capabilities.profile.value,
            "fresh": bool(fresh),
            "lowstate_stale_warning_only": bool(lowstate_stale_warning_only),
            "telemetry_warning": telemetry_warning,
            "real": bool(real),
            "initialized": initialized,
            "torque_on": torque_on,
            "estop": estop,
            "mode": mode,
            "raw_mode": raw_mode,
            "environment": environment_name,
            "motor_q": _copy_vector(motor_q),
            "motor_dq": _copy_vector(motor_dq),
            "joint_q": _copy_vector(joint_q),
            "joint_dq": _copy_vector(joint_dq),
            "imu_quaternion": imu_quaternion,
            "command_q": _copy_vector(command.get("position")),
            "kp": _copy_vector(command.get("kp")),
            "kd": _copy_vector(command.get("kd")),
            "input_lowcmd_hz": input_hz,
            "lowcmd_observer_available": self._lowcmd_sub is not None,
            "home_progress": home_progress,
            "need_to_go_home": need_to_go_home,
            "low_ready": low_ready,
            "walk_low_ready": walk_low_ready,
            "other_writer": (
                writer_at is not None and now - writer_at < self.writer_quiet_s
            ),
            "external_lowcmd": external_lowcmd,
            "external_lowcmd_age_s": (
                None
                if external_lowcmd_at is None
                else now - external_lowcmd_at
            ),
            "status_url": self.status_url,
            "status_error": self._status_error,
            "lowstate_diagnostics": lowstate_diagnostics,
            "ages_s": {
                "lowstate": low_age,
                "robotstate": robot_age,
                "status": web_age,
            },
            "last_service_response": copy.deepcopy(self._last_response),
        }

    @property
    def last_response(self):
        """Most recent service response as a plain dictionary, if any."""

        return copy.deepcopy(self._last_response)

    def require_quiet(self, seconds: float | None = None) -> None:
        seconds = self.writer_quiet_s if seconds is None else float(seconds)
        quiet_since = self._connected_at or self.clock()
        deadline = self.clock() + max(6.0, seconds + 3.0)
        while self.clock() < deadline:
            state = self.snapshot()
            if not state["fresh"]:
                raise RuntimeError("fresh DDS telemetry required while checking LowCmd writers")
            if state["other_writer"]:
                with self._lock:
                    quiet_since = self._writer_at or self.clock()
            if self.clock() - quiet_since >= seconds:
                return
            time.sleep(0.01)
        raise RuntimeError("LowCmd writer quiet timeout")

    # ------------------------------------------------------------------
    # Services and mode waits
    # ------------------------------------------------------------------

    def wait_home(self, *, after: float, timeout: float = 20.0) -> None:
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            state = self.snapshot()
            if (
                state["fresh"]
                and state["mode"] == "HIGH_MOTION_STANDBY"
                and state["home_progress"] == 1
                and state["need_to_go_home"] is False
                and self._observations_after(after)
            ):
                return
            time.sleep(0.02)
        raise RuntimeError("fresh HOME completion timeout")

    def wait_low(self, settle_s: float = 2.0, timeout: float = 10.0) -> None:
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            state = self.snapshot()
            if state["fresh"] and state["mode"] == "LOW":
                with self._lock:
                    low_since = self._low_since
                if low_since is not None and self.clock() - low_since >= settle_s:
                    return
            time.sleep(0.02)
        raise RuntimeError("fresh LOW plus settling timeout")

    def wait_walk_standby(self, *, after: float, timeout: float = 10.0) -> None:
        deadline = self.clock() + timeout
        motion_started = False
        completion_since = None
        while self.clock() < deadline:
            state, observed, now = self._walk_standby_snapshot()
            mode = state.get("mode")
            progress = state.get("home_progress")
            finite_progress = (
                isinstance(progress, (int, float))
                and not isinstance(progress, bool)
                and math.isfinite(progress)
            )
            if state["fresh"]:
                if (
                    mode == "HIGH_MOTION_ACTIVE"
                    and observed["robotstate"] is not None
                    and observed["robotstate"] > after
                ) or (
                    finite_progress
                    and 0 <= progress < 1
                    and observed["status"] is not None
                    and observed["status"] > after
                ):
                    motion_started = True

            explicit_walk_standby = mode == "WALK_HIGH_MOTION_STANDBY"
            coherent_completion = (
                state["fresh"]
                and mode in {
                    "HIGH_MOTION_STANDBY", "WALK_HIGH_MOTION_STANDBY",
                }
                and finite_progress
                and progress == 1
                and state.get("need_to_go_home") is False
                and self._walk_standby_observations_after(observed, after)
                and (motion_started or explicit_walk_standby)
            )
            if coherent_completion:
                if completion_since is None:
                    completion_since = now
                elif (
                    now - completion_since >= 0.2
                    and self._walk_standby_observations_after(
                        observed, completion_since
                    )
                ):
                    return
            else:
                completion_since = None
            time.sleep(0.02)
        raise RuntimeError("fresh WALK_STANDBY completion timeout")

    def wait_walk_low(self, settle_s: float = 2.0, timeout: float = 10.0) -> None:
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            state = self.snapshot()
            if state["fresh"] and state["mode"] == "WALK_LOW":
                with self._lock:
                    walk_low_since = self._walk_low_since
                if (
                    walk_low_since is not None
                    and self.clock() - walk_low_since >= settle_s
                ):
                    return
            time.sleep(0.02)
        raise RuntimeError("fresh WALK_LOW plus settling timeout")

    def _observations_after(self, timestamp: float) -> bool:
        with self._lock:
            stamps = [self._low_at, self._robot_at]
            if self.status_url:
                stamps.append(self._web_at)
            return all(stamp is not None and stamp > timestamp for stamp in stamps)

    def _walk_standby_snapshot(self):
        # Hold the callback lock across both the converted state and its source
        # timestamps so a newer callback cannot be attributed to older fields.
        with self._lock:
            state = self.snapshot()
            observed = {
                "lowstate": self._low_at,
                "robotstate": self._robot_at,
                "status": self._web_at if self.status_url else None,
            }
            return state, observed, self.clock()

    def _walk_standby_observations_after(self, observed, timestamp: float) -> bool:
        sources = ("lowstate", "robotstate")
        if self.status_url:
            sources += ("status",)
        return all(
            observed[source] is not None and observed[source] > timestamp
            for source in sources
        )

    # ------------------------------------------------------------------
    # LowCmd ownership and publishing
    # ------------------------------------------------------------------

    def publish(self, command: dict) -> None:
        attempt_ns = time.monotonic_ns() if self._recorder is not None else None
        message = None
        write_called = False
        write_result = None
        error = None
        try:
            if self._pub is None:
                raise RuntimeError("LowCmd publisher is inactive")
            message = self._make_lowcmd(command)
            write_called = True
            write_result = self._pub.write(message)
            if write_result is False:
                raise RuntimeError("LowCmd write failed")
        except BaseException as exc:
            error = exc
            raise
        finally:
            if self._recorder is not None:
                returned_ns = time.monotonic_ns()
                try:
                    self._recorder.record(
                        {
                            "record_type": "sample",
                            "stream": "lowcmd_out",
                            "source": "local_publish",
                            "source_header": _source_header(message),
                            "host_receive_monotonic_ns": None,
                            "host_publish_attempt_monotonic_ns": attempt_ns,
                            "host_publish_return_monotonic_ns": returned_ns,
                            "data": (
                                _lowcmd_data(message)
                                if message is not None
                                else {"command": copy.deepcopy(command)}
                            ),
                            "outcome": {
                                "write_called": write_called,
                                "write_return": (
                                    write_result
                                    if write_called
                                    and type(write_result)
                                    in (type(None), bool, int, float, str)
                                    else None
                                ),
                                "success": error is None,
                                "error_type": (
                                    None if error is None else type(error).__name__
                                ),
                                "error": None if error is None else str(error),
                                "meaning": (
                                    "local DDS writer return only; it does "
                                    "not prove controller receipt or application"
                                ),
                            },
                        }
                    )
                except Exception as exc:
                    self._recorder.note_capture_error(exc)

    def recording_health(self) -> dict:
        if self._recorder is not None:
            return self._recorder.health()
        if self._recording_final_health is not None:
            return copy.deepcopy(self._recording_final_health)
        return {"enabled": False}

    def hold(self) -> None:
        """Return authority once, confirm fresh STOP, then stop the publisher."""

        try:
            since = self.command("hold")
            deadline = self.clock() + 5.0
            while self.clock() < deadline:
                state = self.snapshot()
                if (
                    state["fresh"]
                    and state["mode"] == "STOP"
                    and self._observations_after(since)
                ):
                    return
                time.sleep(0.01)
            raise RuntimeError("Joint Position Hold acknowledged but fresh STOP not confirmed")
        finally:
            self._drop_publisher()

    def stop_publishing(self) -> None:
        """Withdraw this publisher on an explicit error policy; no mode service."""
        self._drop_publisher()

    def release_overlay(self) -> None:
        """Drop a WALK_LOW overlay publisher without sending Joint Hold.

        The caller must already have confirmed a fresh external policy frame.
        Keeping that check here as well prevents a direct transport caller from
        accidentally turning an unverified loss of our writer into a policy
        handover.
        """

        state = self.snapshot()
        age = state.get("external_lowcmd_age_s")
        if (
            not state.get("fresh")
            or state.get("mode") != "WALK_LOW"
            or not state.get("other_writer")
            or not isinstance(state.get("external_lowcmd"), dict)
            or not _finite_number(age)
            or float(age) > self.writer_quiet_s
        ):
            raise RuntimeError(
                "fresh external WALK_LOW policy frame required before overlay release"
            )
        self._drop_publisher()

    def detach_overlay(self) -> None:
        """Stop only this publisher, without service calls or handover claims.

        For explicitly policy-owned WALK_LOW clients: loss of telemetry must
        not authorize global Joint Hold. This does NOT confirm policy health.
        """
        self._drop_publisher()

    def _drop_publisher(self) -> None:
        if self._pub is not None:
            try:
                self._pub.stop()
            finally:
                self._pub = None
        if self._owner is not None:
            try:
                self._owner.close()
            finally:
                self._owner = None

    def close(self) -> None:
        try:
            if self._pub is not None:
                raise RuntimeError("active LowCmd publisher; call hold() before close()")
            self._stop.set()
            if self._web_thread is not None:
                self._web_thread.join(timeout=1.0)
                self._web_thread = None
            for entity_name in ("_lowcmd_sub", "_robotstate_sub", "_lowstate_sub"):
                entity = getattr(self, entity_name)
                if entity is not None:
                    try:
                        entity.stop()
                    finally:
                        setattr(self, entity_name, None)
            # Destroy the service client's request/response entities while
            # the participant is still alive.  Releasing the participant first
            # can trip CycloneDDS callback guards during a longer live session.
            self.client = None
            if self.channel is not None:
                try:
                    if self.channel.IsInitialized():
                        self.channel.Release()
                finally:
                    self.channel = None
            self._connected = False
        finally:
            if self._recorder is not None:
                self._recording_final_health = self._recorder.close()
                self._recorder = None
