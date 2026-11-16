"""SDK-free CycloneDDS subscriber for the TOW3 ``MasterArmState`` stream.

The type declarations mirror the vendor IDL wire contract, but this module
does not import or link ``igris_c_sdk_public``.  TOW3 data is an exoskeleton
stream and is intentionally kept separate from ``igris_core``'s robot
``LowState``/``LowCmd`` transport.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Callable

import numpy as np

from igris_core import JOINT_COUNT


TOW3_TOPIC = "rt/masterarmstate"
TOW3_TYPE_NAME = "igris_c::msg::dds::MasterArmState"


@dataclass(frozen=True)
class MasterArmSample:
    """Normalized TOW3 sample consumed by the Stage-1 application."""

    sequence: int
    received_ns: int
    q31: np.ndarray
    right_a_pressed: bool
    axes: np.ndarray
    buttons: tuple[int, ...]


def dds_environment(
    dds_xml: Path,
    base_environment: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return an environment with the selected CycloneDDS XML configuration."""

    path = dds_xml.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CycloneDDS XML not found: {path}")
    environment = dict(os.environ if base_environment is None else base_environment)
    environment["CYCLONEDDS_URI"] = path.as_uri()
    return environment


def _load_idl_types():
    """Build the exact MasterArmState type closure lazily.

    Keeping this import lazy lets offline parsing and unit tests run without
    installing the optional CycloneDDS Python binding.
    """

    from dataclasses import dataclass
    from enum import auto

    import cyclonedds.idl as idl
    import cyclonedds.idl.annotations as annotate
    import cyclonedds.idl.types as types

    class MasterArmConnState(
        idl.IdlEnum,
        typename="igris_c.msg.dds.MasterArmConnState",
        default="NOT_INITIALIZED",
    ):
        NOT_INITIALIZED = auto()
        INITIALIZED = auto()
        PUBLISHING = auto()

    @dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class Header(idl.IdlStruct, typename="igris_c.msg.dds.Header"):
        seq: types.uint32
        sec: types.uint32
        nanosec: types.uint32
        frame_id: types.array[types.char, 256]

    @dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class IMUState(idl.IdlStruct, typename="igris_c.msg.dds.IMUState"):
        quaternion: types.array[types.float32, 4]
        gyroscope: types.array[types.float32, 3]
        accelerometer: types.array[types.float32, 3]
        rpy: types.array[types.float32, 3]

    @dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class MotorState(idl.IdlStruct, typename="igris_c.msg.dds.MotorState"):
        q: types.float32
        dq: types.float32
        tau_est: types.float32
        temperature: types.int16
        status_bits: types.uint32

    @dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class JointState(idl.IdlStruct, typename="igris_c.msg.dds.JointState"):
        q: types.float32
        dq: types.float32
        tau_est: types.float32
        status_bits: types.uint32

    @dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class JoyState(idl.IdlStruct, typename="igris_c.msg.dds.JoyState"):
        header: "Header"
        axes: types.sequence[types.float32]
        buttons: types.sequence[types.int32]

    @dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class MasterArmState(
        idl.IdlStruct,
        typename="igris_c.msg.dds.MasterArmState",
    ):
        header: "Header"
        state: "MasterArmConnState"
        imu_state: "IMUState"
        motor_state: types.array["MotorState", 31]
        joint_state: types.array["JointState", 31]
        joy_state: "JoyState"

    # CycloneDDS resolves string forward references through the declaring
    # module, so expose the lazy-built closure there before type support is
    # requested.
    globals().update(
        Header=Header,
        IMUState=IMUState,
        MotorState=MotorState,
        JointState=JointState,
        JoyState=JoyState,
        MasterArmConnState=MasterArmConnState,
        MasterArmState=MasterArmState,
    )
    return SimpleNamespace(MasterArmState=MasterArmState)


def _load_dds_api():
    try:
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader, Subscriber
        from cyclonedds.topic import Topic
        from cyclonedds.util import duration
    except ImportError as exc:
        raise RuntimeError(
            "TOW3 DDS 수신에는 'cyclonedds' Python binding이 필요합니다. "
            "igris_c_sdk_public은 필요하지 않습니다."
        ) from exc
    return SimpleNamespace(
        DataReader=DataReader,
        DomainParticipant=DomainParticipant,
        Policy=Policy,
        Qos=Qos,
        Subscriber=Subscriber,
        Topic=Topic,
        duration=duration,
    )


def _value(obj, name: str, default=None):
    value = getattr(obj, name, default)
    return value() if callable(value) else value


def _to_sample(message) -> MasterArmSample:
    header = _value(message, "header")
    sequence = int(_value(header, "seq", -1))
    states = list(_value(message, "joint_state", ()))
    q31 = np.asarray([_value(state, "q") for state in states], dtype=np.float64)
    joy_state = _value(message, "joy_state")
    axes = np.asarray(_value(joy_state, "axes", ()), dtype=np.float64)
    buttons = tuple(int(value) for value in _value(joy_state, "buttons", ()))
    if sequence < 0:
        raise ValueError("MasterArmState header.seq must be non-negative")
    if q31.shape != (JOINT_COUNT,) or not np.isfinite(q31).all():
        raise ValueError(f"MasterArmState joint_state must contain {JOINT_COUNT} finite q values")
    if len(buttons) != 8 or any(value not in (0, 1) for value in buttons):
        raise ValueError("MasterArmState joy_state.buttons must contain 8 binary values")
    if axes.shape != (6,) or not np.isfinite(axes).all():
        raise ValueError("MasterArmState joy_state.axes must contain 6 finite values")
    q31.setflags(write=False)
    axes.setflags(write=False)
    return MasterArmSample(
        sequence=sequence,
        received_ns=time.monotonic_ns(),
        q31=q31,
        right_a_pressed=bool(buttons[6]),
        axes=axes,
        buttons=buttons,
    )


class MasterArmSubscriber:
    """Own one read-only ``MasterArmState`` DataReader and its thread."""

    def __init__(
        self,
        callback: Callable[[MasterArmSample], None],
        *,
        dds_xml: Path,
        domain: int = 0,
        namespace: str = "igris_c_IG18",
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if type(domain) is not int or not 0 <= domain <= 232:
            raise ValueError("domain must be an integer in the range 0..232")
        self.callback = callback
        self.dds_xml = Path(dds_xml)
        self.domain = domain
        self.namespace = str(namespace).strip("/")
        if not self.namespace.startswith("igris_c_"):
            raise ValueError("namespace must be igris_c_<device>")
        self.on_error = on_error
        self.received = 0
        self.invalid = 0
        self.callback_errors = 0
        self.last_error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reader = None
        self._subscriber = None
        self._topic = None
        self._participant = None

    @property
    def topic(self) -> str:
        return f"{self.namespace}/{TOW3_TOPIC}"

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("MasterArmSubscriber is already started")
        api = _load_dds_api()
        types = _load_idl_types()
        os.environ.update(dds_environment(self.dds_xml))
        self._participant = api.DomainParticipant(self.domain)
        self._topic = api.Topic(self._participant, self.topic, types.MasterArmState)
        self._subscriber = api.Subscriber(self._participant)
        qos = api.Qos(
            api.Policy.Reliability.BestEffort,
            api.Policy.Durability.Volatile,
            api.Policy.History.KeepLast(1024),
        )
        self._reader = api.DataReader(self._subscriber, self._topic, qos=qos)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="tow3-masterarm-dds", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for message in self._reader.take_iter(
                timeout=_load_dds_api().duration(milliseconds=100)
            ):
                if self._stop.is_set():
                    break
                try:
                    sample = _to_sample(message)
                    self.received += 1
                except Exception as exc:
                    self.invalid += 1
                    self._report_error(f"{type(exc).__name__}:{exc}")
                    continue
                try:
                    self.callback(sample)
                except Exception as exc:
                    self.callback_errors += 1
                    self._report_error(f"callback:{type(exc).__name__}:{exc}")
        except Exception as exc:
            if not self._stop.is_set():
                self._report_error(f"reader:{type(exc).__name__}:{exc}")

    def _report_error(self, message: str) -> None:
        self.last_error = message
        if self.on_error is not None:
            self.on_error(message)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._reader = None
        self._subscriber = None
        self._topic = None
        self._participant = None
        self._thread = None
