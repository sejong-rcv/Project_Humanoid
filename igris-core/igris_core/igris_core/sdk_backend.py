"""Direct transport adapter for the manufacturer's ``igris_c_sdk`` wheel.

The adapter is deliberately boring: DDS objects are created only by
``connect()``, a LowCmd publisher is created only by ``acquire()``, and
``hold()`` explicitly stops that publisher before the participant is released.
The public API in :mod:`igris_core.robot` does not expose SDK message types.
"""

from __future__ import annotations

import asyncio
import copy
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid

from .backend import BackendCapabilities, ExecutionProfile
from .recording import JsonlRecorder


class SdkUnavailableError(RuntimeError):
    """The manufacturer's Python SDK is not importable in this environment."""


def _value(obj, name, default=None):
    """Read both pybind getter methods and test doubles with plain attributes."""

    if obj is None:
        return default
    value = getattr(obj, name, default)
    return value() if callable(value) else value


def _enum_name(value):
    name = getattr(value, "name", None)
    if name:
        return str(name)
    return str(value)


def _frame_text(value):
    # SDK 2.1.0.post2 exposes the IDL char[256] as a list of characters.
    if isinstance(value, (list, tuple)):
        value = ''.join(value)
    return str(value).split('\0', 1)[0]


def _copy_vector(values):
    if values is None:
        return None
    try:
        return [float(item) for item in values]
    except (TypeError, ValueError):
        return None


_MISSING = object()


def _optional_value(obj, *names):
    """Return the first SDK field that exists, without inventing a default."""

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


def _number(value, *, integer=False):
    if value is None:
        return None
    try:
        return int(value) if integer else float(value)
    except (TypeError, ValueError, OverflowError):
        return None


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
        "frame_id": None if frame is None else _frame_text(frame),
    }


def _state_items(message, name):
    value = _optional_value(message, name)
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _lowstate_data(message):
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
            }
        )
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


class SdkBackend:
    """Backend using the official Python SDK and optional controller telemetry.

    The SDK exposes DDS LowState/RobotState but does not expose the controller's
    internal torque, E-stop, or final LowCmd fields.  When ``status_url`` is
    supplied, the existing read-only controller WebSocket fills those fields.
    Without it, observation still works, but motion preparation intentionally
    refuses the unknown safety fields instead of guessing them.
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
        writer_quiet_s: float = 3.0,
        record_path: str | os.PathLike[str] | None = None,
        record_metadata: dict | None = None,
        record_queue_size: int = 4096,
        sdk=None,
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
        self.sdk = sdk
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
        self._low_header = self._robot_header = None
        self._low_since = None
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

    def _load_sdk(self):
        if self.sdk is not None:
            return self.sdk
        try:
            self.sdk = importlib.import_module("igris_c_sdk")
        except ImportError as exc:
            raise SdkUnavailableError(
                "igris_c_sdk를 불러오지 못했습니다. 제조사 Python 3.12 환경에서 "
                "SDK wheel을 먼저 설치하세요."
            ) from exc
        return self.sdk

    def _prepare_environment(self) -> None:
        if self.cyclonedds_xml is None:
            return
        try:
            data = self.cyclonedds_xml.read_bytes()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"CycloneDDS XML을 찾을 수 없습니다: {self.cyclonedds_xml}"
            ) from exc
        # Parse through the SDK only after preserving the caller's exact file.
        # The XML is intentionally not rewritten by this package.
        if not data.strip():
            raise ValueError("CycloneDDS XML이 비어 있습니다")
        os.environ["CYCLONEDDS_URI"] = self.cyclonedds_xml.resolve().as_uri()

    def connect(self) -> None:
        if self._connected:
            return
        self._stop.clear()
        try:
            sdk = self._load_sdk()
            self._prepare_environment()
            self.channel = sdk.ChannelFactory.Instance()
            # Releases differ slightly across manufacturer wheel revisions.
            if self.cyclonedds_xml is not None:
                try:
                    self.channel.Init(
                        self.domain_id,
                        self.namespace,
                        self.cyclonedds_xml.read_text(encoding="utf-8"),
                    )
                except TypeError:
                    self.channel.Init(self.domain_id, self.namespace)
            else:
                self.channel.Init(self.domain_id, self.namespace)
            if not self.channel.IsInitialized():
                raise RuntimeError("ChannelFactory 초기화 실패")

            self.client = sdk.IgrisC_Client()
            self.client.Init()
            self.client.SetTimeout(self.service_timeout_ms / 1000.0)

            sensor_qos = sdk.QosProfile.SensorData()
            self._lowstate_sub = sdk.LowStateSubscriber("rt/lowstate", sensor_qos)
            self._robotstate_sub = sdk.RobotStateSubscriber("rt/robotstate")
            self._lowcmd_sub = sdk.LowCmdSubscriber("rt/lowcmd", sensor_qos)
            for entity, callback, label in (
                (self._lowstate_sub, self._on_lowstate, "LowState"),
                (self._robotstate_sub, self._on_robotstate, "RobotState"),
                (self._lowcmd_sub, self._on_lowcmd, "LowCmd"),
            ):
                if not entity.init(callback):
                    raise RuntimeError(f"{label} subscriber 초기화 실패")

            self._connected = True
            self._connected_at = self.clock()
            if self.status_url:
                self._web_thread = threading.Thread(
                    target=self._run_status_loop,
                    name="igris-core-status",
                    daemon=True,
                )
                self._web_thread.start()
            self._wait_transport_fresh(timeout=8.0)
        except BaseException:
            self.close()
            raise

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
        now = self.clock()
        with self._lock:
            stamps = [self._low_at, self._robot_at]
            if self.status_url:
                stamps.append(self._web_at)
            return all(
                stamp is not None and 0 <= now - stamp <= self.stale_after_s
                for stamp in stamps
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
        with self._lock:
            if key is not None and key == self._low_header:
                return
            self._low_header = key
            self._low = message
            self._low_at = self.clock()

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
            raise SdkUnavailableError(
                "status_url을 사용하려면 제조사 환경에 websockets를 설치하세요."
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
        now = self.clock()
        with self._lock:
            low, robot, web = self._low, self._robot, copy.deepcopy(self._web)
            low_at, robot_at, web_at = self._low_at, self._robot_at, self._web_at
            writer_at, low_since = self._writer_at, self._low_since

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

        web_fresh = (web_age is not None and 0 <= web_age <= self.stale_after_s)
        fresh = (
            low_age is not None
            and robot_age is not None
            and 0 <= low_age <= self.stale_after_s
            and 0 <= robot_age <= self.stale_after_s
            and (not self.status_url or web_fresh)
        )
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

        return {
            "profile": self.capabilities.profile.value,
            "fresh": bool(fresh),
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
            "home_progress": home_progress,
            "need_to_go_home": need_to_go_home,
            "low_ready": low_ready,
            "other_writer": (
                writer_at is not None and now - writer_at < self.writer_quiet_s
            ),
            "status_url": self.status_url,
            "status_error": self._status_error,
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
                raise RuntimeError("fresh SDK telemetry required while checking LowCmd writers")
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

    def command(self, name: str) -> float:
        if self.client is None:
            raise RuntimeError("SDK client is not connected")
        sdk, client = self.sdk, self.client
        if name in ("init", "init_bms", "init_motors"):
            init_type = {
                "init": sdk.BmsInitType.BMS_AND_MOTOR_INIT,
                "init_bms": sdk.BmsInitType.BMS_INIT,
                "init_motors": sdk.BmsInitType.MOTOR_INIT,
            }[name]
            response = client.InitBms(
                init_type,
                self.service_timeout_ms,
            )
        elif name == "init_hand":
            response = client.InitHand(self.service_timeout_ms)
        elif name in ("torque_on", "torque_off"):
            torque = (
                sdk.TorqueType.TORQUE_ON
                if name == "torque_on"
                else sdk.TorqueType.TORQUE_OFF
            )
            response = client.SetTorque(torque, self.service_timeout_ms)
        else:
            command_name, preset = {
                "home": ("CONTROL_MODE_CMD_MOTION_PRESET", "HOME"),
                "standby": ("CONTROL_MODE_CMD_MOTION_PRESET", "WALK_STANDBY"),
                "walk": ("CONTROL_MODE_CMD_LOW_LEVEL_WALKMODE_ON", ""),
                "low": ("CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL", ""),
                "high": ("CONTROL_MODE_CMD_HIGH_LEVEL_JOINT_CONTROL", ""),
                "high_walk": ("CONTROL_MODE_CMD_HIGH_LEVEL_WALKMODE_ON", ""),
                "stop": ("CONTROL_MODE_CMD_MOTION_STOP", ""),
                "hold": ("CONTROL_MODE_CMD_JOINT_POSITION_HOLD", ""),
            }.get(name, (None, None))
            if command_name is None:
                raise ValueError(f"unsupported SDK command: {name}")
            response = client.SendControlModeCommand(
                getattr(sdk.ControlModeCommandType, command_name),
                preset,
                False,
                self.service_timeout_ms,
            )

        result = {
            "command": name,
            "success": bool(_value(response, "success", False)),
            "request_id": _value(response, "request_id"),
            "error_code": int(_value(response, "error_code", 0)),
            "message": _value(response, "message", ""),
            "received_at": time.time(),
        }
        self._last_response = result
        if not result["success"]:
            raise RuntimeError(f"SDK service failed: {result['message']}")
        return self.clock()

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

    def _observations_after(self, timestamp: float) -> bool:
        with self._lock:
            stamps = [self._low_at, self._robot_at]
            if self.status_url:
                stamps.append(self._web_at)
            return all(stamp is not None and stamp > timestamp for stamp in stamps)

    # ------------------------------------------------------------------
    # LowCmd ownership and publishing
    # ------------------------------------------------------------------

    def acquire(self) -> None:
        state = self.snapshot()
        if not state["fresh"] or state["mode"] != "LOW":
            raise RuntimeError("fresh LOW telemetry required before acquiring LowCmd")
        if self._pub is not None:
            raise RuntimeError("LowCmd publisher is already active")

        key = hashlib.sha256(
            (str(self.domain_id) + self.namespace).encode("utf-8")
        ).hexdigest()[:20]
        owner = open(f"/tmp/igris-lowcmd-{key}.lock", "a+")
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            publisher = self.sdk.LowCmdPublisher(
                "rt/lowcmd", self.sdk.QosProfile.SensorData()
            )
            if not publisher.init():
                raise RuntimeError("LowCmd publisher initialization failed")
            self._owner, self._pub = owner, publisher
        except BaseException:
            owner.close()
            raise

    def make_lowcmd(self, command: dict, *, active_indices=None):
        """Encode a command without connecting or publishing.

        The default preserves Motion's positive-gain full-body contract.
        A caller explicitly owning fewer axes must provide zero q/dq/tau/kp/kd
        on every other axis. This supports free-base upper-body WALK_LOW use.
        """
        if not isinstance(command, dict):
            raise TypeError("command must be a dictionary")
        fields = {name: command.get(name) for name in ("q", "dq", "tau", "kp", "kd")}
        if any(not isinstance(value, (list, tuple)) or len(value) != 31
               for value in fields.values()):
            raise ValueError("LowCmd q/dq/tau/kp/kd must each contain 31 values")
        for name, values in fields.items():
            if any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in values
            ):
                raise ValueError(f"LowCmd {name} must contain finite numbers")
        if active_indices is None:
            if any(float(value) <= 0 for value in fields["kp"] + fields["kd"]):
                raise ValueError("LowCmd kp/kd must contain positive values")
        else:
            axes = tuple(active_indices)
            if not axes or len(set(axes)) != len(axes) or any(type(i) is not int or not 0 <= i < 31 for i in axes):
                raise ValueError('active_indices must contain unique SDK joint indices')
            if any(value < 0 for value in fields['kp'] + fields['kd']):
                raise ValueError('LowCmd kp/kd must be non-negative')
            if any(values[i] != 0 for values in fields.values() for i in range(31) if i not in axes):
                raise ValueError('LowCmd unowned axes must have zero q/dq/tau/kp/kd')
        modes = command.get("kinematic_modes", [0] * 5)
        if not isinstance(modes, (list, tuple)) or len(modes) != 5:
            raise ValueError("kinematic_modes must contain 5 values")
        if any(type(value) not in (int, bool) or int(value) not in (0, 1)
               for value in modes):
            raise ValueError("kinematic_modes values must be 0 (MS) or 1 (PJS)")

        message = self.sdk.LowCmd()
        header = message.header()
        stamp = time.time_ns()
        header.seq(self._seq % (2**32))
        header.sec(stamp // 1_000_000_000)
        header.nanosec(stamp % 1_000_000_000)
        frame_field = header.frame_id()
        if isinstance(frame_field, (list, tuple)):
            if len(self._frame) >= len(frame_field):
                raise ValueError('publisher frame identity does not fit SDK header')
            header.frame_id(list(self._frame.ljust(len(frame_field), '\0')))
        else:
            header.frame_id(self._frame)
        mode_type = self.sdk.KinematicMode
        message.kinematic_modes([mode_type(int(value)) for value in modes])

        motors = []
        for index in range(31):
            motor = self.sdk.MotorCmd()
            motor.id(index)
            motor.q(float(fields["q"][index]))
            motor.dq(float(fields["dq"][index]))
            motor.tau(float(fields["tau"][index]))
            motor.kp(float(fields["kp"][index]))
            motor.kd(float(fields["kd"][index]))
            motors.append(motor)
        message.motors(motors)
        self._seq += 1
        return message


    def _make_lowcmd(self, command: dict):
        # Preserve existing callers of the original internal encoder.
        return self.make_lowcmd(command)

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
                                    "local SDK publisher write return only; it does "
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
            # the participant is still alive.  Releasing ChannelFactory first
            # can trip CycloneDDS EntityDelegate::prevent_callbacks() during
            # the pybind destructor after a longer live session.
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
