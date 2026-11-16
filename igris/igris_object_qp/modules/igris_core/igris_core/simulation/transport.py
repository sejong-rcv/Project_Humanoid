"""Audited DDS boundary for the manufacturer IG17 simulator.

This module deliberately contains no vendor import or automatic runtime loader.
The proprietary runtime's Python constructor signatures and QoS factory
implementations were not available during the audit.  A supported vendor
environment must therefore inject a factory and message codec implementing the
small SDK-neutral seams below.  Until that happens, construction fails closed.
"""

from __future__ import annotations

import copy
import math
import numbers
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..core.joints import JOINT_COUNT
from .backend import _normalise_lowcmd


AUDITED_DOMAIN_ID = 0
AUDITED_NAMESPACE = "igris_c_IG17"
AUDITED_LOWCMD_TOPIC = "rt/lowcmd"
AUDITED_LOWSTATE_TOPIC = "rt/lowstate"
AUDITED_ROBOTSTATE_TOPIC = "rt/robotstate"
SENSOR_DATA_QOS = "SensorData"
DEFAULT_QOS = "Default"
SERVICES_QOS = "Services"


class ManufacturerSimulatorRuntimeUnavailable(RuntimeError):
    """The audited adapter cannot be opened without the official DDS runtime."""


@dataclass(frozen=True)
class AuditedDdsEndpoint:
    """An immutable endpoint description passed to the injected factory."""

    name: str
    direction: str
    topic: str
    message_type: str
    qos_preset: str
    domain_id: int = AUDITED_DOMAIN_ID
    namespace: str = AUDITED_NAMESPACE

    @property
    def resolved_topic(self) -> str:
        return f"{self.namespace}/{self.topic}"

    @property
    def qos(self) -> str:
        """Compatibility spelling for consumers; the audited term is preset."""

        return self.qos_preset


AUDITED_DDS_ENDPOINTS = (
    AuditedDdsEndpoint(
        "lowcmd", "publisher", AUDITED_LOWCMD_TOPIC,
        "igris_c::msg::dds::LowCmd", SENSOR_DATA_QOS,
    ),
    AuditedDdsEndpoint(
        "lowstate", "subscriber", AUDITED_LOWSTATE_TOPIC,
        "igris_c::msg::dds::LowState", SENSOR_DATA_QOS,
    ),
    AuditedDdsEndpoint(
        "robotstate", "subscriber", AUDITED_ROBOTSTATE_TOPIC,
        "igris_c::msg::dds::RobotState", DEFAULT_QOS,
    ),
    AuditedDdsEndpoint(
        "control_mode_request", "publisher",
        "rt/service/control_mode/request",
        "igris_c::msg::dds::ControlModeCommandRequest", SERVICES_QOS,
    ),
    AuditedDdsEndpoint(
        "simulator_request", "publisher",
        "rt/service/mujoco_sim/request",
        "igris_c::msg::dds::MujocoSimCmd", SERVICES_QOS,
    ),
    AuditedDdsEndpoint(
        "torque_request", "publisher", "rt/service/torque/request",
        "igris_c::msg::dds::TorqueCmd", SERVICES_QOS,
    ),
)
_ENDPOINTS = {endpoint.name: endpoint for endpoint in AUDITED_DDS_ENDPOINTS}
_SERVICE_ENDPOINT_NAMES = (
    "control_mode_request", "simulator_request", "torque_request"
)


class DdsHandle(Protocol):
    def close(self) -> None: ...


class DdsPublisher(DdsHandle, Protocol):
    def publish(self, message: object) -> None: ...


class ManufacturerDdsFactory(Protocol):
    """Vendor-owned object creation and writer-authority seam."""

    def create_publisher(self, endpoint: AuditedDdsEndpoint) -> DdsPublisher: ...

    def create_subscriber(
        self,
        endpoint: AuditedDdsEndpoint,
        callback: Callable[[object], None],
    ) -> DdsHandle: ...

    def claim_writer(
        self, endpoint: AuditedDdsEndpoint, owner: object
    ) -> DdsPublisher: ...

    def release_writer(
        self, endpoint: AuditedDdsEndpoint, owner: object, publisher: DdsPublisher
    ) -> None: ...

    def has_other_writer(
        self, endpoint: AuditedDdsEndpoint, owner: object
    ) -> bool: ...


class ManufacturerMessageCodec(Protocol):
    """Translation seam implemented beside the official message classes."""

    def encode_lowcmd(self, command: Mapping[str, Sequence[float]]) -> object: ...
    def decode_lowstate(self, message: object) -> Mapping: ...
    def decode_robotstate(self, message: object) -> Mapping: ...


def _finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def _positive_finite(value: object, name: str) -> float:
    if not _finite_number(value) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _validate_config(config: Mapping) -> None:
    expected = {
        "transport": "dds",
        "namespace": AUDITED_NAMESPACE,
        "domain_id": AUDITED_DOMAIN_ID,
        "lowcmd_topic": AUDITED_LOWCMD_TOPIC,
        "lowstate_topic": AUDITED_LOWSTATE_TOPIC,
        "robotstate_topic": AUDITED_ROBOTSTATE_TOPIC,
    }
    for name, audited in expected.items():
        if config.get(name) != audited:
            raise ValueError(
                f"simulator.{name} must equal the audited value {audited!r}"
            )


def _state_vector(state: Mapping, name: str) -> list[float]:
    values = state.get(name)
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or len(values) != JOINT_COUNT
        or any(not _finite_number(value) for value in values)
    ):
        raise RuntimeError(f"decoded LowState {name} must contain 31 finite values")
    return [float(value) for value in values]


def _normalise_lowstate(state: Mapping) -> dict:
    if not isinstance(state, Mapping):
        raise RuntimeError("decoded LowState must be a mapping")
    axis_ids = state.get("id", state.get("axis_ids"))
    if (
        isinstance(axis_ids, (str, bytes))
        or not isinstance(axis_ids, Sequence)
        or list(axis_ids) != list(range(JOINT_COUNT))
    ):
        raise RuntimeError("decoded LowState IDs must preserve the 0..30 order")
    return {
        "axis_ids": list(range(JOINT_COUNT)),
        "q": _state_vector(state, "q"),
        "dq": _state_vector(state, "dq"),
        "tau": _state_vector(state, "tau"),
    }


def _normalise_robotstate(state: Mapping) -> dict:
    if not isinstance(state, Mapping):
        raise RuntimeError("decoded RobotState must be a mapping")
    result = {}
    for name in ("initialized", "torque_on", "need_to_go_home"):
        if name in state:
            if type(state[name]) is not bool:
                raise RuntimeError(f"decoded RobotState {name} must be boolean")
            result[name] = state[name]
    if "mode" in state:
        if not isinstance(state["mode"], str) or not state["mode"]:
            raise RuntimeError("decoded RobotState mode must be a non-empty string")
        result["mode"] = state["mode"]
    if "home_progress" in state:
        value = state["home_progress"]
        if type(value) is not int or value not in (0, 1):
            raise RuntimeError("decoded RobotState home_progress must be 0 or 1")
        result["home_progress"] = value
    return result


class ManufacturerDdsTransport:
    """DDS simulator transport using only the source-audited endpoint contract."""

    simulator_version = "runtime-unverified"
    service_emulation_allowed = False

    def __init__(
        self,
        *,
        config: Mapping,
        factory: ManufacturerDdsFactory | None,
        codec: ManufacturerMessageCodec | None,
        stale_after_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("simulator config must be a mapping")
        _validate_config(config)
        if factory is None or codec is None:
            raise ManufacturerSimulatorRuntimeUnavailable(
                "official manufacturer DDS runtime adapter is unavailable; "
                "inject the audited DDS factory and message codec from a "
                "supported vendor environment"
            )
        for name in (
            "create_publisher", "create_subscriber", "claim_writer",
            "release_writer", "has_other_writer",
        ):
            if not callable(getattr(factory, name, None)):
                raise TypeError(f"DDS factory must provide {name}()")
        for name in ("encode_lowcmd", "decode_lowstate", "decode_robotstate"):
            if not callable(getattr(codec, name, None)):
                raise TypeError(f"message codec must provide {name}()")
        if not callable(clock) or not callable(sleeper):
            raise TypeError("clock and sleeper must be callable")

        self.config = copy.deepcopy(dict(config))
        self.factory = factory
        self.codec = codec
        self.fixed_timestep_s = _positive_finite(
            config.get("fixed_timestep_s"), "fixed_timestep_s"
        )
        seed = config.get("seed")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed
        self.stale_after_s = _positive_finite(stale_after_s, "stale_after_s")
        self.last_lowcmd: dict | None = None

        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.RLock()
        self._connected = False
        self._handles: list[DdsHandle] = []
        self._lowcmd_publisher: DdsPublisher | None = None
        self._writer_owner: object | None = None
        self._lowstate: dict | None = None
        self._lowstate_received_at: float | None = None
        self._lowstate_error: RuntimeError | None = None
        self._robotstate: dict = {}
        self._robotstate_error: RuntimeError | None = None

    @classmethod
    def from_config(cls, config: Mapping, **kwargs) -> "ManufacturerDdsTransport":
        return cls(config=config, **kwargs)

    def connect(self) -> None:
        if self._connected:
            return
        created: list[DdsHandle] = []
        try:
            created.append(self.factory.create_subscriber(
                _ENDPOINTS["lowstate"], self._on_lowstate
            ))
            created.append(self.factory.create_subscriber(
                _ENDPOINTS["robotstate"], self._on_robotstate
            ))
            for name in _SERVICE_ENDPOINT_NAMES:
                created.append(self.factory.create_publisher(_ENDPOINTS[name]))
        except BaseException:
            for handle in reversed(created):
                handle.close()
            raise
        self._handles = created
        self._connected = True

    def close(self) -> None:
        if self._writer_owner is not None:
            raise RuntimeError("active LowCmd writer; release it before close()")
        for handle in reversed(self._handles):
            handle.close()
        self._handles.clear()
        self._connected = False

    def clock(self) -> float:
        return float(self._clock())

    def advance(self, dt: float) -> None:
        if not _finite_number(dt) or float(dt) < 0.0:
            raise ValueError("advance dt must be a finite non-negative number")
        self._sleeper(float(dt))

    def _on_lowstate(self, message: object) -> None:
        received_at = self.clock()
        try:
            state = _normalise_lowstate(self.codec.decode_lowstate(message))
        except (TypeError, ValueError, RuntimeError) as exc:
            error = RuntimeError(f"invalid manufacturer LowState: {exc}")
            with self._lock:
                self._lowstate_error = error
            raise error from exc
        with self._lock:
            self._lowstate = state
            self._lowstate_received_at = received_at
            self._lowstate_error = None

    def _on_robotstate(self, message: object) -> None:
        try:
            state = _normalise_robotstate(self.codec.decode_robotstate(message))
        except (TypeError, ValueError, RuntimeError) as exc:
            error = RuntimeError(f"invalid manufacturer RobotState: {exc}")
            with self._lock:
                self._robotstate_error = error
            raise error from exc
        with self._lock:
            self._robotstate = state
            self._robotstate_error = None

    def snapshot(self) -> dict:
        with self._lock:
            if self._lowstate_error is not None:
                raise RuntimeError(str(self._lowstate_error))
            if self._robotstate_error is not None:
                raise RuntimeError(str(self._robotstate_error))
            if self._lowstate is None or self._lowstate_received_at is None:
                raise RuntimeError("manufacturer LowState has not been received")
            state = copy.deepcopy(self._lowstate)
            state.update(copy.deepcopy(self._robotstate))
            age_s = self.clock() - self._lowstate_received_at
            state.update({
                "fresh": 0.0 <= age_s <= self.stale_after_s,
                "age_s": age_s,
                "last_lowcmd": copy.deepcopy(self.last_lowcmd),
                "writer_active": self._writer_owner is not None,
                "adapter_ready": False,
                "runtime_verified": False,
            })
            return state

    def supports_service(self, name: str) -> bool:
        del name
        # Request endpoints are source-audited, but responses/timeouts are not.
        return False

    def command(self, name: str) -> float:
        raise ManufacturerSimulatorRuntimeUnavailable(
            f"manufacturer simulator service semantics are runtime-unverified: {name}"
        )

    def claim_writer(self, owner: object) -> None:
        if not self._connected:
            raise RuntimeError("manufacturer DDS transport is not connected")
        if self._writer_owner is not None:
            raise RuntimeError("LowCmd writer is already active")
        if self.factory.has_other_writer(_ENDPOINTS["lowcmd"], owner):
            raise RuntimeError("another LowCmd writer is active")
        publisher = self.factory.claim_writer(_ENDPOINTS["lowcmd"], owner)
        self._lowcmd_publisher = publisher
        self._writer_owner = owner

    def release_writer(self, owner: object) -> None:
        if self._writer_owner is not owner:
            return
        publisher = self._lowcmd_publisher
        if publisher is None:
            raise RuntimeError("LowCmd writer publisher is missing")
        self.factory.release_writer(_ENDPOINTS["lowcmd"], owner, publisher)
        self._lowcmd_publisher = None
        self._writer_owner = None

    def has_other_writer(self, owner: object) -> bool:
        return bool(self.factory.has_other_writer(_ENDPOINTS["lowcmd"], owner))

    def publish(self, command: Mapping[str, Sequence[float]]) -> None:
        if self._writer_owner is None or self._lowcmd_publisher is None:
            raise RuntimeError("LowCmd publisher is inactive")
        normalised = _normalise_lowcmd(command, require_ids=True)
        message = self.codec.encode_lowcmd(copy.deepcopy(normalised))
        self._lowcmd_publisher.publish(message)
        self.last_lowcmd = copy.deepcopy(normalised)
