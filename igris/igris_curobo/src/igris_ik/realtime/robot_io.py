"""JSON-over-ZMQ contract between the monitor and the robot, plus a hardware-free stand-in.

Two single-frame UTF-8 JSON streams, both in 31-axis SDK order
(:data:`igris_ik.constants.SDK_JOINT_NAMES`)::

    state   (robot PUB, default tcp://*:5560, 100 Hz)
      {"seq": 7, "t_wall": 1788330000.5, "t_robot": 12.5, "ns": "igris_c_001",
       "q": [31], "dq": [31], "tau": [31], "mode": "PJS",
       "imu_quat": [4], "imu_gyro": [3], "imu_acc": [3]}

    command (robot SUB bind, default tcp://*:5561; the monitor PUB connects)
      {"seq": 7, "t_wall": 1788330000.5, "q": [31], "dq": [31], "kp": [31], "kd": [31],
       "kinematic_modes": [5]}

``t_robot`` and ``mode`` may be ``null``; ``kinematic_modes`` is one flag per kinematic group
(1 = PJS). The three ``imu_*`` fields are the LowState IMU block verbatim (``imu_quat`` is
wxyz, the world pose of the IMU site -- :mod:`igris_ik.realtime.gravity` turns it into a
pelvis tilt) and are absent from an older bridge, where they read ``None``. The DDS bridge
speaks the same schema from the robot side, so :class:`FakeRobot` is a drop-in replacement
for the real arm in every downstream test.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import threading
import time
from typing import Sequence

import numpy as np

from igris_ik.geometry import multiply_wxyz
from igris_ik.realtime.gravity import IMU_MOUNT_WXYZ

STATE_BIND = "tcp://*:5560"
COMMAND_BIND = "tcp://*:5561"
JOINT_COUNT = 31
KINEMATIC_MODE_COUNT = 5
FAKE_NS = "fake"


def _vector(values: Sequence[float], size: int, label: str, *, non_negative: bool = False):
    raw = np.asarray(values)
    if raw.dtype.kind == "b":
        raise ValueError(f"{label} must contain {size} finite real values")
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite real values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite real values")
    if non_negative and (result < 0.0).any():
        raise ValueError(f"{label} must be non-negative")
    result.setflags(write=False)
    return result


def _modes(values: Sequence[int], label: str):
    raw = np.asarray(values)
    if raw.dtype.kind == "b":
        raise ValueError(f"{label} must contain {KINEMATIC_MODE_COUNT} values in {{0, 1}}")
    try:
        result = np.array(values, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{label} must contain {KINEMATIC_MODE_COUNT} values in {{0, 1}}"
        ) from exc
    if result.shape != (KINEMATIC_MODE_COUNT,) or not np.isin(result, (0, 1)).all():
        raise ValueError(f"{label} must contain {KINEMATIC_MODE_COUNT} values in {{0, 1}}")
    result.setflags(write=False)
    return result


def _integer(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _decode(payload: bytes | str, label: str) -> Mapping:
    try:
        decoded = json.loads(payload)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(decoded, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return decoded


def _require(payload: Mapping, key: str, label: str):
    if key not in payload:
        raise ValueError(f"{label} is missing '{key}'")
    return payload[key]


@dataclass(frozen=True)
class RobotState:
    """One robot state frame: owned, read-only 31-axis vectors in SDK order."""

    seq: int
    t_wall: float
    t_robot: float | None
    ns: str
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    mode: str | None = None
    # the LowState IMU block, ``None`` when the publisher does not send it (older bridge)
    imu_quat: tuple[float, float, float, float] | None = None
    imu_gyro: tuple[float, float, float] | None = None
    imu_acc: tuple[float, float, float] | None = None

    # Optional observed output-minus-motor angles (rad); q remains SDK motor q.
    joint_offsets: np.ndarray | None = None
    joint_offsets_t_wall: float | None = None

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "seq", _integer(self.seq, "seq"))
        set_(self, "t_wall", _finite(self.t_wall, "t_wall"))
        if self.t_robot is not None:
            set_(self, "t_robot", _finite(self.t_robot, "t_robot"))
        set_(self, "ns", str(self.ns))
        for name in ("q", "dq", "tau"):
            set_(self, name, _vector(getattr(self, name), JOINT_COUNT, name))
        if (self.joint_offsets is None) != (self.joint_offsets_t_wall is None):
            raise ValueError("joint_offsets and their timestamp must be provided together")
        if self.joint_offsets is not None:
            set_(self, "joint_offsets", _vector(self.joint_offsets, JOINT_COUNT, "joint_offsets"))
            set_(self, "joint_offsets_t_wall", _finite(self.joint_offsets_t_wall, "joint_offsets_t_wall"))
        if self.mode is not None:
            set_(self, "mode", str(self.mode))
        for name, size in (("imu_quat", 4), ("imu_gyro", 3), ("imu_acc", 3)):
            values = getattr(self, name)
            if values is not None:
                set_(self, name, tuple(_vector(values, size, name).tolist()))

    def to_json(self) -> bytes:
        return json.dumps(
            {
                "seq": self.seq,
                "t_wall": self.t_wall,
                "t_robot": self.t_robot,
                "ns": self.ns,
                "q": self.q.tolist(),
                "dq": self.dq.tolist(),
                "tau": self.tau.tolist(),
                "mode": self.mode,
                "imu_quat": self.imu_quat,
                "imu_gyro": self.imu_gyro,
                "imu_acc": self.imu_acc,
                "joint_offsets": None if self.joint_offsets is None else self.joint_offsets.tolist(),
                "joint_offsets_t_wall": self.joint_offsets_t_wall,
            }
        ).encode()

    @classmethod
    def from_json(cls, payload: bytes | str) -> "RobotState":
        """Decode and validate one state frame, or raise ``ValueError``."""
        decoded = _decode(payload, "state")
        t_robot = decoded.get("t_robot")
        mode = decoded.get("mode")
        return cls(
            seq=_integer(_require(decoded, "seq", "state"), "seq"),
            t_wall=_finite(_require(decoded, "t_wall", "state"), "t_wall"),
            t_robot=None if t_robot is None else _finite(t_robot, "t_robot"),
            ns=str(_require(decoded, "ns", "state")),
            q=_require(decoded, "q", "state"),
            dq=_require(decoded, "dq", "state"),
            tau=_require(decoded, "tau", "state"),
            mode=None if mode is None else str(mode),
            imu_quat=decoded.get("imu_quat"),
            imu_gyro=decoded.get("imu_gyro"),
            imu_acc=decoded.get("imu_acc"),
            joint_offsets=decoded.get("joint_offsets"),
            joint_offsets_t_wall=decoded.get("joint_offsets_t_wall"),
        )


@dataclass(frozen=True)
class RobotCommand:
    """One command frame: target 31-axis position/velocity with its PD gains."""

    seq: int
    t_wall: float
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    kinematic_modes: np.ndarray

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "seq", _integer(self.seq, "seq"))
        set_(self, "t_wall", _finite(self.t_wall, "t_wall"))
        for name in ("q", "dq"):
            set_(self, name, _vector(getattr(self, name), JOINT_COUNT, name))
        for name in ("kp", "kd"):
            set_(self, name, _vector(getattr(self, name), JOINT_COUNT, name, non_negative=True))
        set_(self, "kinematic_modes", _modes(self.kinematic_modes, "kinematic_modes"))

    def to_json(self) -> bytes:
        return json.dumps(
            {
                "seq": self.seq,
                "t_wall": self.t_wall,
                "q": self.q.tolist(),
                "dq": self.dq.tolist(),
                "kp": self.kp.tolist(),
                "kd": self.kd.tolist(),
                "kinematic_modes": self.kinematic_modes.tolist(),
            }
        ).encode()

    @classmethod
    def from_json(cls, payload: bytes | str) -> "RobotCommand":
        """Decode and validate one command frame, or raise ``ValueError``."""
        decoded = _decode(payload, "command")
        return cls(
            seq=_integer(_require(decoded, "seq", "command"), "seq"),
            t_wall=_finite(_require(decoded, "t_wall", "command"), "t_wall"),
            q=_require(decoded, "q", "command"),
            dq=_require(decoded, "dq", "command"),
            kp=_require(decoded, "kp", "command"),
            kd=_require(decoded, "kd", "command"),
            kinematic_modes=_require(decoded, "kinematic_modes", "command"),
        )


class RobotStateSubscriber:
    """Latest-only subscriber to the robot state stream.

    ``zmq.CONFLATE`` for the same reason as :class:`igris_ik.realtime.zmq_source`: a monitor
    that falls behind should skip sequence numbers, not display an ever-growing delay. The
    stream is a trust boundary, so a corrupt frame counts in ``dropped_malformed`` and costs
    one tick instead of ending the session.
    """

    def __init__(self, endpoint: str, *, recv_timeout_ms: int = 200) -> None:
        import zmq

        timeout = int(recv_timeout_ms)
        if timeout <= 0:
            raise ValueError("recv_timeout_ms must be a positive integer")
        self.endpoint = str(endpoint)
        self.received_messages = 0
        self.dropped_malformed = 0
        self.last_state: RobotState | None = None
        self._received_at_s: float | None = None
        self._closed = False
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        try:
            self._socket.setsockopt(zmq.CONFLATE, 1)
            self._socket.setsockopt(zmq.RCVTIMEO, timeout)
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.setsockopt(zmq.SUBSCRIBE, b"")
            self._socket.connect(self.endpoint)
        except BaseException:
            # a bad endpoint would otherwise leave an open socket behind, and term() blocks
            # forever on one
            self._closed = True
            self._socket.close(0)
            self._context.term()
            raise

    def receive(self) -> RobotState | None:
        """Return the newest state, or ``None`` on timeout or a malformed frame."""
        import zmq

        try:
            payload = self._socket.recv()
        except zmq.Again:
            return None
        self.received_messages += 1
        try:
            state = RobotState.from_json(payload)
        except ValueError:
            self.dropped_malformed += 1
            return None
        self.last_state = state
        self._received_at_s = time.monotonic()
        return state

    def age_s(self) -> float:
        """Seconds since the last accepted frame; ``inf`` before the first one."""
        if self._received_at_s is None:
            return math.inf
        return time.monotonic() - self._received_at_s

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._socket.close(0)
        self._context.term()


class RobotCommandPublisher:
    """PUB side of the command stream; connects to the robot's (or FakeRobot's) SUB bind."""

    def __init__(self, endpoint: str) -> None:
        import zmq

        self.endpoint = str(endpoint)
        self.sent_messages = 0
        self._closed = False
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB)
        try:
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.connect(self.endpoint)
        except BaseException:
            self._closed = True
            self._socket.close(0)
            self._context.term()
            raise

    def send(self, command: RobotCommand) -> None:
        if not isinstance(command, RobotCommand):
            raise ValueError("command must be a RobotCommand")
        self._socket.send(command.to_json())
        self.sent_messages += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._socket.close(0)
        self._context.term()


def imu_quaternion(base_tilt_rpy_deg) -> tuple[float, float, float, float]:
    """The IMU quaternion a base standing at ``(roll, pitch, yaw)`` degrees would publish.

    ``q_imu = q_base * q_mount`` with the site mount of
    :data:`igris_ik.realtime.gravity.IMU_MOUNT_WXYZ` -- the inverse of what
    :func:`igris_ik.realtime.gravity.base_rotation_from_imu` reads back, so an upright base
    (the default) publishes the mount quaternion itself.
    """
    angles = _vector(base_tilt_rpy_deg, 3, "base_tilt_rpy_deg")
    quaternion = np.asarray(IMU_MOUNT_WXYZ, dtype=np.float64)
    for axis, degrees in enumerate(angles):  # roll (x), pitch (y), yaw (z), applied in order
        half = math.radians(float(degrees)) / 2.0
        turn = np.zeros(4)
        turn[0], turn[axis + 1] = math.cos(half), math.sin(half)
        quaternion = multiply_wxyz(turn, quaternion)
    return tuple(float(value) for value in quaternion)


class FakeRobot:
    """A robot-shaped ZMQ peer with a first-order lag body, for running without hardware.

    Each published axis relaxes towards the commanded position with time constant ``tau_s``
    (``q += (q_cmd - q) * min(1, dt / tau_s)``) while its ``kp`` is positive; a ``kp == 0``
    axis is left where it is, which is how the SDK's per-axis release behaves. This is a
    stand-in for the transport and the contract, not a dynamics model -- there is no inertia,
    no gravity, and ``kd`` only rides along in the command.

    ``base_tilt_rpy_deg`` leans the (still perfectly rigid) base: it only changes the
    published ``imu_quat``, which is what the monitor's gravity alignment reads. ``mode`` is
    the robotstate string put in every frame, for callers that gate on it (and may be set
    while running). ``slow_start_rad`` is the vendor SlowStartModule: a command that far from
    the measured pose on any driven axis is ignored, so the robot sits where it is until the
    caller commands its *current* pose. :meth:`jump` is the other half -- the controller
    moving the joints on its own, which is what the WALK_LOW entry does.
    """

    def __init__(
        self,
        state_bind: str = STATE_BIND,
        cmd_bind: str = COMMAND_BIND,
        hz: float = 100.0,
        tau_s: float = 0.08,
        q0: Sequence[float] | None = None,
        base_tilt_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
        mode: str = "FAKE",
        slow_start_rad: float | None = None,
    ) -> None:
        import zmq

        from igris_ik.configuration import RobotConfiguration

        rate = float(hz)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("hz must be finite and positive")
        lag = float(tau_s)
        if not math.isfinite(lag) or lag <= 0.0:
            raise ValueError("tau_s must be finite and positive")
        self.hz = rate
        self.tau_s = lag
        self.dropped_malformed = 0
        default = RobotConfiguration.default().q_sdk if q0 is None else q0
        self._q = _vector(default, JOINT_COUNT, "q0").copy()
        self._q_cmd: np.ndarray | None = None
        self._kp: np.ndarray | None = None
        self.imu_quat = imu_quaternion(base_tilt_rpy_deg)
        self.mode = str(mode)
        self.slow_start_rad = None if slow_start_rad is None else float(slow_start_rad)
        self._state = RobotState(
            seq=0,
            t_wall=time.time(),
            t_robot=0.0,
            ns=FAKE_NS,
            q=self._q,
            dq=np.zeros(JOINT_COUNT),
            tau=np.zeros(JOINT_COUNT),
            mode=self.mode,
            imu_quat=self.imu_quat,
        )
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._closed = False
        self._context = zmq.Context()
        self._state_socket = self._context.socket(zmq.PUB)
        self._cmd_socket = self._context.socket(zmq.SUB)
        try:
            self._state_socket.setsockopt(zmq.LINGER, 0)
            self._state_socket.bind(str(state_bind))
            self._cmd_socket.setsockopt(zmq.CONFLATE, 1)
            self._cmd_socket.setsockopt(zmq.RCVTIMEO, 100)
            self._cmd_socket.setsockopt(zmq.LINGER, 0)
            self._cmd_socket.setsockopt(zmq.SUBSCRIBE, b"")
            self._cmd_socket.bind(str(cmd_bind))
        except BaseException:
            self._close_sockets()
            raise

    def start(self) -> None:
        """Start the command and state threads; a second call is a no-op."""
        if self._threads or self._closed:
            return
        self._threads = [
            threading.Thread(target=self._command_loop, name="fake-robot-cmd", daemon=True),
            threading.Thread(target=self._state_loop, name="fake-robot-state", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Stop both threads and release the sockets; safe before ``start`` and twice."""
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads = []
        self._close_sockets()

    def snapshot(self) -> RobotState:
        """The most recently published state."""
        with self._lock:
            return self._state

    def jump(self, indices, delta: float) -> None:
        """Displace ``indices`` of the measured pose, and of the pose it is holding against."""
        with self._lock:
            self._q = self._q.copy()
            self._q[indices] += float(delta)
            if self._q_cmd is not None:
                self._q_cmd = self._q_cmd.copy()
                self._q_cmd[indices] = self._q[indices]

    def _command_loop(self) -> None:
        import zmq

        while not self._stop.is_set():
            try:
                payload = self._cmd_socket.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                return
            try:
                command = RobotCommand.from_json(payload)
            except ValueError:
                self.dropped_malformed += 1
                continue
            with self._lock:
                driven = command.kp > 0.0
                if (
                    self.slow_start_rad is not None
                    and driven.any()
                    and np.abs(command.q - self._q)[driven].max() > self.slow_start_rad
                ):
                    continue   # SlowStartModule: too far from where the robot actually is
                self._q_cmd = command.q
                self._kp = command.kp

    def _state_loop(self) -> None:
        import zmq

        period_s = 1.0 / self.hz
        started_at = time.perf_counter()
        previous = started_at
        next_at = started_at
        sequence = 0
        while not self._stop.is_set():
            now = time.perf_counter()
            dt = max(now - previous, 1e-6)
            previous = now
            sequence += 1
            state = self._step(sequence, dt, now - started_at)
            try:
                self._state_socket.send(state.to_json())
            except zmq.ZMQError:
                return
            next_at += period_s
            delay = next_at - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)
            else:
                next_at = time.perf_counter()

    def _step(self, sequence: int, dt: float, uptime_s: float) -> RobotState:
        with self._lock:
            q_cmd, kp = self._q_cmd, self._kp
            previous_q = self._q
            if q_cmd is None or kp is None:
                q = previous_q
                tau = np.zeros(JOINT_COUNT)
            else:
                q = previous_q.copy()
                driven = kp > 0.0
                q[driven] += (q_cmd[driven] - q[driven]) * min(1.0, dt / self.tau_s)
                # reported against the reported q, so state and effort stay consistent
                tau = kp * (q_cmd - q)
            state = RobotState(
                seq=sequence,
                t_wall=time.time(),
                t_robot=uptime_s,
                ns=FAKE_NS,
                q=q,
                dq=(q - previous_q) / dt,
                tau=tau,
                mode=self.mode,
                imu_quat=self.imu_quat,
            )
            self._q = state.q
            self._state = state
        return state

    def _close_sockets(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._state_socket.close(0)
        self._cmd_socket.close(0)
        self._context.term()
