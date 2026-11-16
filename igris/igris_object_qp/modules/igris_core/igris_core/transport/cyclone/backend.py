"""Direct CycloneDDS transport for the IGRIS-C low-level contract.

This backend uses the public ``igris_c::msg::dds`` type contract directly.
The transport has no dependency on the manufacturer's Python/C++ SDK.

No CycloneDDS import happens at module import time.  Simulation and contract
tests can therefore import :mod:`igris_core` without the optional
``cyclonedds`` wheel installed.
"""

from __future__ import annotations

import fcntl
import gc
import hashlib
import importlib
import logging
import math
import threading
import time
import uuid
from types import SimpleNamespace

from ..base import DdsBackendBase, _value


class CycloneDdsUnavailableError(RuntimeError):
    """The optional CycloneDDS Python binding is not available."""


def _load_dds_api():
    try:
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.pub import DataWriter, Publisher
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader, Subscriber
        from cyclonedds.topic import Topic
        from cyclonedds.util import duration
    except ImportError as exc:
        raise CycloneDdsUnavailableError(
            "raw CycloneDDS backend를 사용하려면 optional extra "
            "'igris-core[dds]' (cyclonedds Python binding)를 설치하세요."
        ) from exc
    return SimpleNamespace(
        DataReader=DataReader,
        DataWriter=DataWriter,
        DomainParticipant=DomainParticipant,
        Policy=Policy,
        Publisher=Publisher,
        Qos=Qos,
        Subscriber=Subscriber,
        Topic=Topic,
        duration=duration,
    )


def _load_message_types():
    try:
        return importlib.import_module(".types", __package__)
    except ImportError as exc:
        raise CycloneDdsUnavailableError(
            "CycloneDDS message types를 불러오지 못했습니다. "
            "cyclonedds Python binding 설치 상태를 확인하세요."
        ) from exc


def _qos(api, preset):
    """Return QoS presets matching the public SDK's documented profiles."""

    policy = api.Policy
    if preset == "sensor":
        return api.Qos(
            policy.Reliability.BestEffort,
            policy.Durability.Volatile,
            policy.History.KeepLast(5),
        )
    if preset in {"default", "services"}:
        return api.Qos(
            policy.Reliability.Reliable(api.duration(seconds=1)),
            policy.Durability.Volatile,
            policy.History.KeepLast(10),
        )
    raise ValueError(f"unknown CycloneDDS QoS preset: {preset}")


def _resolve_topic(namespace, topic):
    return f"{str(namespace).strip('/')}/{str(topic).lstrip('/')}"


class _CycloneSubscription:
    """Small callback-thread adapter around ``DataReader.take_iter``."""

    def __init__(self, api, participant, topic, data_type, qos, callback, on_error):
        self._api = api
        self._callback = callback
        self._on_error = on_error
        self._stop = threading.Event()
        self._thread = None
        self._error = None
        self._topic_name = topic
        self._phase = "created"
        self._error_phase = None
        self._samples_received = 0
        self._last_sample_at = None
        self._callback_started_at = None
        self._last_callback_duration_s = None
        self._max_callback_duration_s = 0.0
        self._take_iter_cycles = 0
        self._last_cycle_at = None
        self._timeouts = 0
        self._last_timeout_at = None
        self._last_timeout_status = None
        self._topic = api.Topic(participant, topic, data_type)
        self._subscriber = api.Subscriber(participant)
        self._reader = api.DataReader(self._subscriber, self._topic, qos=qos)

    @property
    def error(self):
        return self._error

    def diagnostics(self):
        """Lock-free observational counters, not an alternative freshness gate."""
        last_sample_at = self._last_sample_at
        callback_started_at = self._callback_started_at
        last_cycle_at = self._last_cycle_at
        last_timeout_at = self._last_timeout_at
        now = time.monotonic()
        return {
            "topic": self._topic_name,
            "thread_alive": self._thread is not None and self._thread.is_alive(),
            "phase": self._phase,
            "received_count": self._samples_received,
            "last_sample_age_s": (
                None if last_sample_at is None else now - last_sample_at
            ),
            "callback_in_progress_s": (
                None if callback_started_at is None else now - callback_started_at
            ),
            "last_callback_duration_s": self._last_callback_duration_s,
            "max_callback_duration_s": self._max_callback_duration_s,
            "error_phase": self._error_phase,
            "error_type": None if self._error is None else type(self._error).__name__,
            "error": None if self._error is None else str(self._error),
            "take_iter_cycles": self._take_iter_cycles,
            "cycle_age_s": None if last_cycle_at is None else now - last_cycle_at,
            "timeout_count": self._timeouts,
            "last_timeout_age_s": None if last_timeout_at is None else now - last_timeout_at,
            "last_timeout_dds_status": self._last_timeout_status,
        }

    def _cache_timeout_status(self):
        # Query only on the owning reader thread after take_iter timed out.
        # snapshot()/the control guard only read this cache, never call DDS.
        status = {}
        for label, name in (
            ("matched", "get_subscription_matched_status"),
            ("lost", "get_sample_lost_status"),
            ("liveliness", "get_liveliness_changed_status"),
        ):
            getter = getattr(self._reader, name, None)
            if not callable(getter):
                continue
            try:
                value = getter()
                status[label] = {field: int(getattr(value, field)) for field, *_ in value._fields_}
            except Exception as exc:
                status[label] = {"diagnostic_error": str(exc)}
        self._last_timeout_status = status

    def start(self):
        if self._thread is not None:
            return True
        self._thread = threading.Thread(
            target=self._run,
            name=f"igris-core-dds-sub:{self._topic_name}",
            daemon=True,
        )
        self._thread.start()
        return True

    def _run(self):
        wait = self._api.duration(milliseconds=100)
        while not self._stop.is_set():
            self._phase = "waiting_for_sample"
            self._take_iter_cycles += 1
            self._last_cycle_at = time.monotonic()
            try:
                for sample in self._reader.take_iter(timeout=wait):
                    if self._stop.is_set():
                        break
                    self._samples_received += 1
                    self._last_sample_at = time.monotonic()
                    self._callback_started_at = self._last_sample_at
                    self._phase = "callback"
                    self._callback(sample)
                    elapsed = time.monotonic() - self._callback_started_at
                    self._last_callback_duration_s = elapsed
                    self._max_callback_duration_s = max(self._max_callback_duration_s, elapsed)
                    self._callback_started_at = None
                    self._phase = "waiting_for_sample"
                if not self._stop.is_set():
                    self._timeouts += 1
                    self._last_timeout_at = time.monotonic()
                    self._phase = "timeout_diagnostics"
                    self._cache_timeout_status()
                    self._phase = "waiting_for_sample"
            except BaseException as exc:
                if self._stop.is_set():
                    break
                self._error = exc
                self._error_phase = self._phase
                self._phase = "failed"
                logging.getLogger(__name__).exception(
                    "CycloneDDS subscriber failed: topic=%s phase=%s received=%s",
                    self._topic_name, self._error_phase, self._samples_received,
                )
                if self._on_error is not None:
                    self._on_error(exc)
                break

    def stop(self):
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._reader = None
        self._subscriber = None
        self._topic = None
        self._thread = None


class _CyclonePublisher:
    """Small writer adapter with the ``write``/``stop`` backend shape."""

    def __init__(self, api, participant, topic, data_type, qos):
        self._topic = api.Topic(participant, topic, data_type)
        self._publisher = api.Publisher(participant)
        self._writer = api.DataWriter(self._publisher, self._topic, qos=qos)

    def write(self, message):
        if self._writer is None:
            raise RuntimeError("CycloneDDS writer is stopped")
        return self._writer.write(message)

    def stop(self):
        self._writer = None
        self._publisher = None
        self._topic = None


class _CycloneChannel:
    """Own the participant and all direct DDS entities in dependency order."""

    def __init__(self, api, *, domain_id, namespace):
        self._api = api
        self._domain_id = domain_id
        self._namespace = namespace
        self._participant = None
        self._children = []

    @property
    def participant(self):
        if self._participant is None:
            raise RuntimeError("CycloneDDS participant is not initialized")
        return self._participant

    def Init(self):
        if self._participant is not None:
            return
        self._participant = self._api.DomainParticipant(self._domain_id)

    def IsInitialized(self):
        return self._participant is not None

    def resolved_topic(self, topic):
        return _resolve_topic(self._namespace, topic)

    def create_subscriber(self, topic, data_type, qos, callback, on_error):
        entity = _CycloneSubscription(
            self._api,
            self.participant,
            self.resolved_topic(topic),
            data_type,
            qos,
            callback,
            on_error,
        )
        self._children.append(entity)
        return entity

    def create_publisher(self, topic, data_type, qos):
        entity = _CyclonePublisher(
            self._api,
            self.participant,
            self.resolved_topic(topic),
            data_type,
            qos,
        )
        self._children.append(entity)
        return entity

    def Release(self):
        children = list(reversed(self._children))
        self._children.clear()
        try:
            for child in children:
                child.stop()
        finally:
            participant = self._participant
            self._participant = None
            del participant
            gc.collect()


class _CycloneServiceClient:
    """Request publisher/response subscriber for the public DDS services."""

    _SPECS = {
        "bms_init": (
            "rt/service/bms_init/request",
            "rt/service/bms_init/response",
            "BmsInitCmd",
        ),
        "torque": (
            "rt/service/torque/request",
            "rt/service/torque/response",
            "TorqueCmd",
        ),
        "hand_init": (
            "rt/service/hand_init/request",
            "rt/service/hand_init/response",
            "HandInitRequest",
        ),
        "control_mode": (
            "rt/service/control_mode/request",
            "rt/service/control_mode/response",
            "ControlModeCommandRequest",
        ),
        "mujoco_sim": (
            "rt/service/mujoco_sim/request",
            "rt/service/mujoco_sim/response",
            "MujocoSimCmd",
        ),
    }

    def __init__(self, channel, api, types, timeout_ms, on_error):
        self._channel = channel
        self._types = types
        self._timeout_ms = timeout_ms
        self._pending = {}
        self._lock = threading.RLock()
        self._closed = False
        self._writers = {}
        self._subscriptions = {}
        qos = _qos(api, "services")
        for name, (request_topic, response_topic, request_type) in self._SPECS.items():
            self._writers[name] = channel.create_publisher(
                request_topic, getattr(types, request_type), qos
            )
            self._subscriptions[name] = channel.create_subscriber(
                response_topic,
                types.ServiceResponse,
                qos,
                self._on_response,
                on_error,
            )
        for subscription in self._subscriptions.values():
            if not subscription.start():
                raise RuntimeError("CycloneDDS service response subscriber initialization failed")

    @staticmethod
    def _header(types):
        stamp = time.time_ns()
        return types.Header(
            0,
            stamp // 1_000_000_000,
            stamp % 1_000_000_000,
            ["\x00"] * 256,
        )

    def _on_response(self, response):
        request_id = str(_value(response, "request_id", ""))
        with self._lock:
            item = self._pending.pop(request_id, None)
        if item is not None:
            item["response"] = response
            item["event"].set()

    def _call(self, name, request, request_id, timeout_ms=None):
        event = threading.Event()
        item = {"event": event, "response": None}
        with self._lock:
            if self._closed:
                raise RuntimeError("CycloneDDS service client is closed")
            self._pending[request_id] = item
        try:
            self._writers[name].write(request)
        except BaseException:
            with self._lock:
                self._pending.pop(request_id, None)
            raise
        wait_s = (self._timeout_ms if timeout_ms is None else timeout_ms) / 1000.0
        if not event.wait(wait_s):
            with self._lock:
                self._pending.pop(request_id, None)
            raise TimeoutError(f"CycloneDDS service response timeout: {name}")
        return item["response"]

    def init_bms(self, init_type, timeout_ms):
        request_id = uuid.uuid4().hex
        request = self._types.BmsInitCmd(
            self._header(self._types), request_id, init_type
        )
        return self._call("bms_init", request, request_id, timeout_ms)

    def set_torque(self, torque, timeout_ms):
        request_id = uuid.uuid4().hex
        request = self._types.TorqueCmd(
            self._header(self._types), request_id, torque
        )
        return self._call("torque", request, request_id, timeout_ms)

    def init_hand(self, timeout_ms):
        request_id = uuid.uuid4().hex
        request = self._types.HandInitRequest(
            self._header(self._types), request_id
        )
        return self._call("hand_init", request, request_id, timeout_ms)

    def send_control_mode(self, command_type, preset_id, is_cyclic, timeout_ms):
        request_id = uuid.uuid4().hex
        request = self._types.ControlModeCommandRequest(
            self._header(self._types),
            request_id,
            command_type,
            str(preset_id),
            bool(is_cyclic),
        )
        return self._call("control_mode", request, request_id, timeout_ms)

    def send_mujoco(self, command_type, timeout_ms):
        request_id = uuid.uuid4().hex
        request = self._types.MujocoSimCmd(
            self._header(self._types), request_id, command_type
        )
        return self._call("mujoco_sim", request, request_id, timeout_ms)

    def close(self):
        with self._lock:
            self._closed = True
            pending = list(self._pending.values())
            self._pending.clear()
        for item in pending:
            item["event"].set()
        for subscription in self._subscriptions.values():
            subscription.stop()
        for writer in self._writers.values():
            writer.stop()
        self._subscriptions.clear()
        self._writers.clear()


class CycloneDdsBackend(DdsBackendBase):
    """Real-profile backend using CycloneDDS directly."""

    def __init__(self, *, dds_api=None, message_types=None, **kwargs):
        super().__init__(**kwargs)
        self._dds_api = dds_api
        self._message_types = message_types
        self._sensor_qos = None

    def _load_raw_runtime(self):
        if self._dds_api is None:
            self._dds_api = _load_dds_api()
        if self._message_types is None:
            self._message_types = _load_message_types()
        return self._dds_api, self._message_types

    def _on_dds_error(self, label, error):
        with self._lock:
            self._status_error = f"{label}: {error}"

    def _wait_transport_fresh(self, timeout: float) -> None:
        deadline = self.clock() + timeout
        while self.clock() < deadline:
            if self._transport_fresh():
                return
            time.sleep(0.02)
        if self._status_error is not None:
            raise RuntimeError(f"CycloneDDS subscriber error: {self._status_error}")
        raise RuntimeError("LowState/RobotState telemetry connection timeout")

    def connect(self) -> None:
        if self._connected:
            return
        self._stop.clear()
        try:
            self._prepare_environment()
            api, types = self._load_raw_runtime()
            self.channel = _CycloneChannel(
                api, domain_id=self.domain_id, namespace=self.namespace
            )
            self.channel.Init()
            if not self.channel.IsInitialized():
                raise RuntimeError("CycloneDDS participant initialization failed")

            self._sensor_qos = _qos(api, "sensor")
            default_qos = _qos(api, "default")
            self.client = _CycloneServiceClient(
                self.channel,
                api,
                types,
                self.service_timeout_ms,
                lambda exc: self._on_dds_error("service response", exc),
            )
            self._lowstate_sub = self.channel.create_subscriber(
                "rt/lowstate",
                types.LowState,
                self._sensor_qos,
                self._on_lowstate,
                lambda exc: self._on_dds_error("lowstate", exc),
            )
            self._robotstate_sub = self.channel.create_subscriber(
                "rt/robotstate",
                types.RobotState,
                default_qos,
                self._on_robotstate,
                lambda exc: self._on_dds_error("robotstate", exc),
            )
            self._lowcmd_sub = self.channel.create_subscriber(
                "rt/lowcmd",
                types.LowCmd,
                self._sensor_qos,
                self._on_lowcmd,
                lambda exc: self._on_dds_error("lowcmd", exc),
            )
            subscriptions = (
                (self._lowstate_sub, "LowState"),
                (self._robotstate_sub, "RobotState"),
                (self._lowcmd_sub, "LowCmd"),
            )
            for entity, label in subscriptions:
                if not entity.start():
                    raise RuntimeError(
                        f"{label} CycloneDDS subscriber initialization failed"
                    )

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

    def command(self, name: str) -> float:
        if self.client is None:
            raise RuntimeError("CycloneDDS service client is not connected")
        types = self._message_types
        if name in ("init", "init_bms", "init_motors"):
            init_type = {
                "init": types.BmsInitType.BMS_AND_MOTOR_INIT,
                "init_bms": types.BmsInitType.BMS_INIT,
                "init_motors": types.BmsInitType.MOTOR_INIT,
            }[name]
            response = self.client.init_bms(init_type, self.service_timeout_ms)
        elif name == "init_hand":
            response = self.client.init_hand(self.service_timeout_ms)
        elif name in ("torque_on", "torque_off"):
            torque = (
                types.TorqueType.TORQUE_ON
                if name == "torque_on"
                else types.TorqueType.TORQUE_OFF
            )
            response = self.client.set_torque(torque, self.service_timeout_ms)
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
                raise ValueError(f"unsupported CycloneDDS command: {name}")
            response = self.client.send_control_mode(
                getattr(types.ControlModeCommandType, command_name),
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
            raise RuntimeError(f"CycloneDDS service failed: {result['message']}")
        return self.clock()

    def acquire(self, *, allow_other_writer: bool = False) -> None:
        state = self.snapshot()
        if not state["fresh"] or state["mode"] not in {"LOW", "WALK_LOW"}:
            raise RuntimeError(
                "fresh LOW telemetry required before acquiring LowCmd "
                "(WALK_LOW is also accepted)"
            )
        if self._pub is not None:
            raise RuntimeError("LowCmd publisher is already active")
        if self.channel is None or self._sensor_qos is None:
            raise RuntimeError("CycloneDDS transport is not connected")

        key = hashlib.sha256(
            (str(self.domain_id) + self.namespace).encode("utf-8")
        ).hexdigest()[:20]
        owner = open(f"/tmp/igris-lowcmd-{key}.lock", "a+")
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            publisher = self.channel.create_publisher(
                "rt/lowcmd", self._message_types.LowCmd, self._sensor_qos
            )
            self._owner, self._pub = owner, publisher
        except BaseException:
            owner.close()
            raise

    @staticmethod
    def _validate_lowcmd(command):
        if not isinstance(command, dict):
            raise TypeError("command must be a dictionary")
        fields = {
            name: command.get(name) for name in ("q", "dq", "tau", "kp", "kd")
        }
        if any(
            not isinstance(value, (list, tuple)) or len(value) != 31
            for value in fields.values()
        ):
            raise ValueError("LowCmd q/dq/tau/kp/kd must each contain 31 values")
        for name, values in fields.items():
            if any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in values
            ):
                raise ValueError(f"LowCmd {name} must contain finite numbers")
        if any(float(value) <= 0 for value in fields["kp"] + fields["kd"]):
            raise ValueError("LowCmd kp/kd must contain positive values")
        modes = command.get("kinematic_modes", [0] * 5)
        if not isinstance(modes, (list, tuple)) or len(modes) != 5:
            raise ValueError("kinematic_modes must contain 5 values")
        if any(
            type(value) not in (int, bool) or int(value) not in (0, 1)
            for value in modes
        ):
            raise ValueError("kinematic_modes values must be 0 (MS) or 1 (PJS)")
        return fields, modes

    def _make_lowcmd(self, command: dict):
        fields, modes = self._validate_lowcmd(command)
        types = self._message_types or _load_message_types()
        frame = list(self._frame[:255])
        frame.extend(["\x00"] * (256 - len(frame)))
        stamp = time.time_ns()
        header = types.Header(
            self._seq % (2**32),
            stamp // 1_000_000_000,
            stamp % 1_000_000_000,
            frame,
        )
        message = types.LowCmd(
            header,
            [types.KinematicMode(int(value)) for value in modes],
            [
                types.MotorCmd(
                    index,
                    float(fields["q"][index]),
                    float(fields["dq"][index]),
                    float(fields["tau"][index]),
                    float(fields["kp"][index]),
                    float(fields["kd"][index]),
                )
                for index in range(31)
            ],
        )
        self._seq += 1
        return message

    def close(self) -> None:
        try:
            if self._pub is not None:
                raise RuntimeError("active LowCmd publisher; call hold() before close()")
            self._stop.set()
            if self._web_thread is not None:
                self._web_thread.join(timeout=1.0)
                self._web_thread = None
            if self.client is not None:
                try:
                    self.client.close()
                finally:
                    self.client = None
            for entity_name in ("_lowcmd_sub", "_robotstate_sub", "_lowstate_sub"):
                entity = getattr(self, entity_name)
                if entity is not None:
                    try:
                        entity.stop()
                    finally:
                        setattr(self, entity_name, None)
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


__all__ = ["CycloneDdsBackend", "CycloneDdsUnavailableError"]
