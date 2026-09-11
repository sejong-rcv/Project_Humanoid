from __future__ import annotations

from collections.abc import Callable
import math
import threading
import time
from typing import Any

from .config import RelayConfig, RelayMode
from .messages import HeaderData, LowCmdData, LowStateData, MotorCmdData


LOWCMD_TOPIC = "rt/lowcmd"
LOWSTATE_TOPIC = "rt/lowstate"
TWIST_TOPIC = "rt/cmd_vel"
CONTROL_REQUEST_TOPIC = "rt/service/control_mode/request"
CONTROL_RESPONSE_TOPIC = "rt/service/control_mode/response"


def _frame_id_to_text(chars: list[str]) -> str:
    return "".join(chars).split("\x00", 1)[0]


def _text_to_frame_id(text: str) -> list[str]:
    encoded = list(text[:255])
    return encoded + ["\x00"] * (256 - len(encoded))


def lowcmd_from_sdk(message: Any) -> LowCmdData:
    header = message.header()
    motors = tuple(
        MotorCmdData(int(m.id()), float(m.q()), float(m.dq()), float(m.tau()),
                     float(m.kp()), float(m.kd()))
        for m in message.motors()
    )
    return LowCmdData(
        HeaderData(int(header.seq()), int(header.sec()), int(header.nanosec()),
                   _frame_id_to_text(header.frame_id())),
        tuple(int(mode) for mode in message.kinematic_modes()),
        motors,
    )


def lowcmd_to_sdk(snapshot: LowCmdData, sdk: Any) -> Any:
    message = sdk.LowCmd()
    header = message.header()
    header.seq(snapshot.header.seq)
    header.sec(snapshot.header.sec)
    header.nanosec(snapshot.header.nanosec)
    header.frame_id(_text_to_frame_id(snapshot.header.frame_id))
    message.kinematic_modes([sdk.KinematicMode(value) for value in snapshot.kinematic_modes])
    target_motors = message.motors()
    if len(target_motors) != len(snapshot.motors):
        raise ValueError(f"SDK LowCmd expects {len(target_motors)} motors, got {len(snapshot.motors)}")
    for target, source in zip(target_motors, snapshot.motors):
        target.id(source.id)
        target.q(source.q)
        target.dq(source.dq)
        target.tau(source.tau)
        target.kp(source.kp)
        target.kd(source.kd)
    return message


def _imu_wxyz_from_sdk(message: Any) -> tuple[float, ...] | None:
    try:
        quaternion = tuple(float(value) for value in message.imu_state().quaternion())
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if len(quaternion) != 4 or not all(math.isfinite(value) for value in quaternion):
        return None
    return quaternion


def lowstate_from_sdk(message: Any, *, received_at: float | None = None) -> LowStateData:
    return LowStateData(
        received_at=time.monotonic() if received_at is None else received_at,
        joint_q=tuple(float(joint.q()) for joint in message.joint_state()),
        imu_wxyz=_imu_wxyz_from_sdk(message),
        sdk_message=message,
    )


class SdkBridge:
    def __init__(self, config: RelayConfig, cyclonedds_xml_text: str,
                 mode: RelayMode, sdk_module=None):
        if sdk_module is None:
            import igris_c_sdk as sdk_module
        self.sdk = sdk_module
        self.config = config
        self.xml = cyclonedds_xml_text
        self.mode = RelayMode(mode)
        self.upstream = sdk_module.ChannelFactory()
        self.downstream = sdk_module.ChannelFactory()
        self._publishers: list[Any] = []
        self._subscribers: list[Any] = []
        self._started = False
        self._lock = threading.Lock()
        self._pub: dict[str, Any] = {}

    def _publisher(self, key: str, cls_name: str, factory: Any, topic: str, qos: Any) -> None:
        publisher = getattr(self.sdk, cls_name)(factory, topic, qos)
        if not publisher.init():
            raise RuntimeError(f"failed to initialize {cls_name} on {topic}")
        self._pub[key] = publisher
        self._publishers.append(publisher)

    def _subscriber(self, cls_name: str, factory: Any, topic: str, qos: Any,
                    callback: Callable[[Any], None]) -> None:
        subscriber = getattr(self.sdk, cls_name)(factory, topic, qos)
        if not subscriber.init(callback):
            raise RuntimeError(f"failed to initialize {cls_name} on {topic}")
        self._subscribers.append(subscriber)

    def start(self, callbacks: dict[str, Callable[[Any], None]]) -> None:
        with self._lock:
            if self._started:
                return
            self.upstream.Init(self.config.tow3.domain_id, self.config.tow3.namespace, self.xml)
            self.downstream.Init(self.config.target.domain_id, self.config.target.namespace, self.xml)
            sensor = self.sdk.QosProfile.SensorData()
            default = self.sdk.QosProfile.Default()
            services = self.sdk.QosProfile.Services()
            self._publisher("lowcmd", "LowCmdPublisher", self.downstream, LOWCMD_TOPIC, sensor)
            self._publisher("twist", "WalkTwistPublisher", self.downstream, TWIST_TOPIC, default)
            self._publisher("control_request", "ControlModeCommandRequestPublisher",
                            self.downstream, CONTROL_REQUEST_TOPIC, services)
            if self.mode is RelayMode.RELAY:
                self._publisher("lowstate", "LowStatePublisher",
                                self.upstream, LOWSTATE_TOPIC, sensor)
                self._publisher("control_response", "ServiceResponsePublisher",
                                self.upstream, CONTROL_RESPONSE_TOPIC, services)
            self._subscriber("LowCmdSubscriber", self.upstream, LOWCMD_TOPIC, sensor,
                             callbacks["lowcmd"])
            if self.mode is RelayMode.DUAL_SIM:
                self._subscriber("LowStateSubscriber", self.upstream, LOWSTATE_TOPIC, sensor,
                                 callbacks["upstream_lowstate"])
            self._subscriber("LowStateSubscriber", self.downstream, LOWSTATE_TOPIC, sensor,
                             callbacks["downstream_lowstate"])
            self._subscriber("WalkTwistSubscriber", self.upstream, TWIST_TOPIC, default,
                             callbacks["twist"])
            self._subscriber("ControlModeCommandRequestSubscriber", self.upstream,
                             CONTROL_REQUEST_TOPIC, services, callbacks["control_request"])
            if self.mode is RelayMode.RELAY:
                self._subscriber("ServiceResponseSubscriber", self.downstream,
                                 CONTROL_RESPONSE_TOPIC, services, callbacks["control_response"])
            self._started = True

    def write_lowcmd(self, command: LowCmdData) -> None:
        self._pub["lowcmd"].write(lowcmd_to_sdk(command, self.sdk))

    def write_lowstate(self, state: LowStateData | Any) -> None:
        if self.mode is RelayMode.DUAL_SIM:
            raise RuntimeError("dual-sim has no upstream LowState writer")
        message = state.sdk_message if isinstance(state, LowStateData) else state
        if message is None:
            raise ValueError("LowState snapshot has no SDK message for lossless forwarding")
        self._pub["lowstate"].write(message)

    def write_twist(self, message: Any) -> None:
        self._pub["twist"].write(message)

    def write_control_request(self, message: Any) -> None:
        self._pub["control_request"].write(message)

    def write_control_response(self, message: Any) -> None:
        if self.mode is RelayMode.DUAL_SIM:
            raise RuntimeError("dual-sim does not forward target service responses upstream")
        self._pub["control_response"].write(message)

    def stop(self) -> None:
        with self._lock:
            if not self._started and not (self._publishers or self._subscribers):
                return
            for endpoint in reversed(self._subscribers):
                endpoint.stop()
            for endpoint in reversed(self._publishers):
                endpoint.stop()
            self._subscribers.clear()
            self._publishers.clear()
            self._pub.clear()
            self.downstream.Release()
            self.upstream.Release()
            self._started = False
