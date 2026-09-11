"""Lazy adapter around the existing Python 3.12 IGRIS-C native SDK."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import math
import threading
import time
from typing import Any

from igris_pyroki.robot.types import (
    CommandFrame,
    LowCmdSnapshot,
    LowStateSnapshot,
)


def _normalized_wxyz(values: Any, label: str) -> tuple[float, float, float, float]:
    try:
        quaternion = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain four finite real values") from exc
    if len(quaternion) != 4 or not all(math.isfinite(value) for value in quaternion):
        raise ValueError(f"{label} must contain four finite real values")
    norm = math.sqrt(sum(value * value for value in quaternion))
    if norm <= 1.0e-12:
        raise ValueError(f"{label} must have non-zero norm")
    result = tuple(value / norm for value in quaternion)
    if result[0] < 0.0:
        result = tuple(-value for value in result)
    return result


def _multiply_wxyz(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return _normalized_wxyz(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        "corrected IMU quaternion",
    )


def _inverse_wxyz(
    quaternion: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w, x, y, z = quaternion
    return w, -x, -y, -z


def _axis_angle_wxyz(
    axis: tuple[float, float, float], angle: float
) -> tuple[float, float, float, float]:
    half_angle = angle / 2.0
    scale = math.sin(half_angle)
    return _normalized_wxyz(
        (math.cos(half_angle), *(scale * value for value in axis)),
        "waist joint quaternion",
    )


def _rpy_from_wxyz(
    quaternion: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    w, x, y, z = quaternion
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch_term = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(pitch_term)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _pelvis_orientation_from_imu_wxyz(
    imu_wxyz: Any,
    joint_positions: Any,
    torso_to_imu_wxyz: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
    raw_imu = _normalized_wxyz(imu_wxyz, "LowState IMU quaternion")
    joints = tuple(float(value) for value in joint_positions)
    if len(joints) != 31 or not all(math.isfinite(value) for value in joints):
        raise ValueError("joint_positions must contain 31 finite real values")
    waist_yaw, waist_roll, waist_pitch = joints[:3]
    pelvis_to_torso = _multiply_wxyz(
        _multiply_wxyz(
            _axis_angle_wxyz((0.0, -1.0, 0.0), waist_pitch),
            _axis_angle_wxyz((-1.0, 0.0, 0.0), waist_roll),
        ),
        _axis_angle_wxyz((0.0, 0.0, -1.0), waist_yaw),
    )
    pelvis_to_imu = _multiply_wxyz(pelvis_to_torso, torso_to_imu_wxyz)
    pelvis_wxyz = _multiply_wxyz(raw_imu, _inverse_wxyz(pelvis_to_imu))
    return pelvis_wxyz, _rpy_from_wxyz(pelvis_wxyz)


class IgrisSdkTransport:
    """Convert native messages and delegate 300 Hz streaming to the SDK."""

    def __init__(
        self,
        domain_id: int,
        namespace: str,
        *,
        lowcmd_topic: str = "rt/lowcmd",
        lowstate_topic: str = "rt/lowstate",
        imu_mount_wxyz: Any = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0),
        rate_hz: float = 300.0,
        sdk_module: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(domain_id, bool) or not isinstance(domain_id, int) or domain_id < 0:
            raise ValueError("domain_id must be a non-negative integer")
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        for name, value in (("lowcmd_topic", lowcmd_topic), ("lowstate_topic", lowstate_topic)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        resolved_rate = float(rate_hz)
        if not math.isfinite(resolved_rate) or resolved_rate <= 0.0:
            raise ValueError("rate_hz must be finite and positive")
        if not callable(clock):
            raise ValueError("clock must be callable")
        if sdk_module is None:
            try:
                sdk_module = importlib.import_module("igris_c_sdk")
            except ImportError as exc:
                raise RuntimeError(
                    "igris_c_sdk is unavailable; run in the shipped SDK Python 3.12 "
                    "Pixi environment or rebuild its native wheel for this Python ABI"
                ) from exc

        self.domain_id = domain_id
        self.namespace = namespace.strip()
        self.lowcmd_topic = lowcmd_topic.strip()
        self.lowstate_topic = lowstate_topic.strip()
        self.imu_mount_wxyz = _normalized_wxyz(
            imu_mount_wxyz, "imu_mount_wxyz"
        )
        self.rate_hz = resolved_rate
        self._sdk = sdk_module
        self._clock = clock
        self._lock = threading.RLock()
        self._channel = None
        self._lowcmd_subscriber = None
        self._lowstate_subscriber = None
        self._streamer = None
        self._started = False
        self._closed = False

    def start(
        self,
        on_lowcmd: Callable[[LowCmdSnapshot], None],
        on_lowstate: Callable[[LowStateSnapshot], None],
    ) -> None:
        if not callable(on_lowcmd) or not callable(on_lowstate):
            raise ValueError("subscriber callbacks must be callable")
        with self._lock:
            if self._closed:
                raise RuntimeError("transport is closed")
            if self._started:
                return

        qos = self._sdk.QosProfile.SensorData()
        channel = self._sdk.ChannelFactory.Instance()
        channel.Init(self.domain_id, self.namespace)
        if not channel.IsInitialized():
            raise RuntimeError("IGRIS-C ChannelFactory initialization failed")
        lowcmd_subscriber = self._sdk.LowCmdSubscriber(self.lowcmd_topic, qos)
        lowstate_subscriber = self._sdk.LowStateSubscriber(self.lowstate_topic, qos)

        def command_callback(message: Any) -> None:
            motors = message.motors()
            received_at = float(self._clock())
            on_lowcmd(
                LowCmdSnapshot(
                    [motor.q() for motor in motors],
                    [motor.dq() for motor in motors],
                    [motor.tau() for motor in motors],
                    [motor.kp() for motor in motors],
                    [motor.kd() for motor in motors],
                    [int(mode) for mode in message.kinematic_modes()],
                    received_at,
                    int(message.header().seq()),
                )
            )

        def state_callback(message: Any) -> None:
            joints = message.joint_state()
            joint_positions = tuple(joint.q() for joint in joints)
            try:
                body_wxyz, body_rpy = _pelvis_orientation_from_imu_wxyz(
                    message.imu_state().quaternion(),
                    joint_positions,
                    self.imu_mount_wxyz,
                )
            except (AttributeError, RuntimeError, TypeError, ValueError, OverflowError):
                body_wxyz = None
                body_rpy = None
            on_lowstate(
                LowStateSnapshot(
                    joint_positions,
                    float(self._clock()),
                    imu_wxyz=body_wxyz,
                    imu_rpy=body_rpy,
                )
            )

        try:
            if not lowcmd_subscriber.init(command_callback):
                raise RuntimeError("LowCmd subscriber initialization failed")
            if not lowstate_subscriber.init(state_callback):
                raise RuntimeError("LowState subscriber initialization failed")
        except Exception:
            lowcmd_subscriber.stop()
            lowstate_subscriber.stop()
            if channel.IsInitialized():
                channel.Release()
            raise

        with self._lock:
            self._channel = channel
            self._lowcmd_subscriber = lowcmd_subscriber
            self._lowstate_subscriber = lowstate_subscriber
            self._started = True

    def stop_command_capture(self) -> None:
        with self._lock:
            subscriber = self._lowcmd_subscriber
            self._lowcmd_subscriber = None
        if subscriber is not None:
            subscriber.stop()

    def start_stream(
        self, frame: CommandFrame, command_timeout_s: float
    ) -> None:
        self._require_frame(frame)
        timeout = self._require_timeout(command_timeout_s)
        with self._lock:
            streamer = self._streamer
        if streamer is None:
            self.prepare_stream(frame, timeout)
            with self._lock:
                streamer = self._streamer
        assert streamer is not None
        streamer.set_command_timeout(timeout)
        streamer.set_target(
            frame.q.tolist(),
            frame.dq.tolist(),
            frame.tau.tolist(),
            frame.kp.tolist(),
            frame.kd.tolist(),
            0.0,
        )
        if not streamer.start():
            raise RuntimeError("native MIT command streamer start failed")

    def prepare_stream(
        self, frame: CommandFrame, command_timeout_s: float
    ) -> None:
        self._require_frame(frame)
        timeout = self._require_timeout(command_timeout_s)
        with self._lock:
            if not self._started or self._closed:
                raise RuntimeError("transport must be started before streaming")
            if self._streamer is not None:
                raise RuntimeError("native streamer is already prepared")
        streamer = self._sdk.MitCommandStreamer(
            self.lowcmd_topic,
            self._sdk.QosProfile.SensorData(),
            self.rate_hz,
        )
        prepare = getattr(streamer, "prepare", None)
        if prepare is None:
            streamer.stop()
            raise RuntimeError(
                "igris_c_sdk MitCommandStreamer lacks prepare/start lifecycle; "
                "rebuild and reinstall the shipped Python 3.12 compatibility wheel"
            )
        if not prepare(frame.q.tolist(), frame.kp.tolist(), frame.kd.tolist()):
            streamer.stop()
            raise RuntimeError("native MIT command streamer preparation failed")
        streamer.set_command_timeout(timeout)
        streamer.set_target(
            frame.q.tolist(),
            frame.dq.tolist(),
            frame.tau.tolist(),
            frame.kp.tolist(),
            frame.kd.tolist(),
            0.0,
        )
        with self._lock:
            self._streamer = streamer

    def update_stream(
        self, frame: CommandFrame, smoothing_seconds: float
    ) -> None:
        self._require_frame(frame)
        smoothing = float(smoothing_seconds)
        if not math.isfinite(smoothing) or smoothing < 0.0:
            raise ValueError("smoothing_seconds must be finite and non-negative")
        if smoothing != 0.0:
            raise ValueError(
                "native smoothing is disabled because it overwrites frozen-axis dq"
            )
        with self._lock:
            streamer = self._streamer
        if streamer is None:
            raise RuntimeError("native streamer is not active")
        streamer.set_target(
            frame.q.tolist(),
            frame.dq.tolist(),
            frame.tau.tolist(),
            frame.kp.tolist(),
            frame.kd.tolist(),
            smoothing,
        )

    def stream_counts(self) -> tuple[int, int]:
        with self._lock:
            streamer = self._streamer
        if streamer is None:
            return 0, 0
        return int(streamer.publish_count), int(streamer.deadline_miss_count)

    def stop_stream(self) -> None:
        """Stop and release only the LowCmd writer; keep subscribers alive."""
        with self._lock:
            streamer = self._streamer
            self._streamer = None
        if streamer is not None:
            streamer.stop()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            streamer = self._streamer
            lowcmd_subscriber = self._lowcmd_subscriber
            lowstate_subscriber = self._lowstate_subscriber
            channel = self._channel
            self._streamer = None
            self._lowcmd_subscriber = None
            self._lowstate_subscriber = None
            self._channel = None
        for entity in (streamer, lowcmd_subscriber, lowstate_subscriber):
            if entity is not None:
                entity.stop()
        # Native entity destructors must run while the participant is alive.
        # stop() alone leaves SDK wrapper resources owned by these locals;
        # releasing the participant first can assert in prevent_callbacks().
        del entity, streamer, lowcmd_subscriber, lowstate_subscriber
        if channel is not None and channel.IsInitialized():
            channel.Release()

    @staticmethod
    def _require_frame(frame: CommandFrame) -> None:
        if not isinstance(frame, CommandFrame):
            raise ValueError("frame must be a CommandFrame")

    @staticmethod
    def _require_timeout(command_timeout_s: float) -> float:
        timeout = float(command_timeout_s)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("command_timeout_s must be finite and positive")
        return timeout
