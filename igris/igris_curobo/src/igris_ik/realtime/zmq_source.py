"""Quest HMD JSON pose stream (ZMQ PUB) turned into latest-only tracker samples.

The HMD app binds ``tcp://*:5557`` and publishes one UTF-8 JSON frame per tracker tick::

    {"seq": 1, "t_capture": 1788330000.123456, "t_capture_monotonic_ns": 123456789012345,
     "ee_frame": "robot_base",
     "left":  {"pos": [x, y, z], "quat": [x, y, z, w]},
     "right": {"pos": [x, y, z], "quat": [x, y, z, w]}}

Positions are metres in the robot base (pelvis) frame and quaternions are **xyzw**;
:class:`igris_ik.geometry.Pose` stores wxyz, so the parser reorders them. Optional
``head`` (the HMD pose, ``hmd`` is accepted as an older alias) and ``gripper`` fields may be
present; ``gripper`` is ignored.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import time

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.geometry import Pose, UpperBodyTargets, multiply_wxyz as _multiply_wxyz
from igris_ik.realtime.types import TrackerSample
from igris_ik.realtime.arm_retarget import ArmObservation, parse_arm_observation

EE_FRAME = "robot_base"
# How far a sequence number may fall back before it reads as a restarted publisher rather
# than a stale frame. A Quest app relaunch starts over at 1; live reordering is a few frames.
SEQUENCE_RESET_GAP = 30


@dataclass(frozen=True)
class PoseMessage:
    """One decoded stream message. Build it with :func:`parse_pose_message`, which validates."""

    seq: int
    t_capture_s: float
    t_capture_monotonic_ns: int | None
    ee_frame: str
    left: Pose
    right: Pose
    hmd: Pose | None = None
    enable: bool | None = None
    stop: bool = False
    arms: ArmObservation | None = None


def _require(payload: Mapping, key: str, label: str = "message"):
    if key not in payload:
        raise ValueError(f"{label} is missing '{key}'")
    return payload[key]


def _integer(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _pose(entry, label: str) -> Pose:
    if not isinstance(entry, Mapping):
        raise ValueError(f"{label} must be an object with 'pos' and 'quat'")
    position = _require(entry, "pos", label)
    quaternion = _require(entry, "quat", label)
    if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
        raise ValueError(f"{label}.quat must be four values in xyzw order")
    x, y, z, w = quaternion
    try:
        return Pose(position, [w, x, y, z])
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def parse_pose_message(payload: bytes | str) -> PoseMessage:
    """Decode and validate one stream frame, or raise ``ValueError``."""
    try:
        decoded = json.loads(payload)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as exc:
        raise ValueError(f"message is not valid JSON: {exc}") from exc
    if not isinstance(decoded, Mapping):
        raise ValueError("message must be a JSON object")
    ee_frame = _require(decoded, "ee_frame")
    if ee_frame != EE_FRAME:
        raise ValueError(f"ee_frame must be {EE_FRAME!r}, got {ee_frame!r}")
    sequence = _integer(_require(decoded, "seq"), "seq")
    if sequence < 0:
        raise ValueError("seq must be non-negative")
    # the publisher sends "head"; "hmd" is the older name for the same pose
    head_key = "head" if "head" in decoded else "hmd"
    head = decoded.get(head_key)
    enable, stop = None, False
    if "buttons" in decoded:
        buttons = decoded["buttons"]
        if not isinstance(buttons, Mapping):
            raise ValueError("buttons must contain left/right objects")
        grips = []
        for side in ("left", "right"):
            button = _require(buttons, side, "buttons")
            if not isinstance(button, Mapping):
                raise ValueError("buttons must contain left/right objects")
            grip = _finite(_require(button, "hand_trigger", side), "hand_trigger")
            if not 0 <= grip <= 1:
                raise ValueError("hand_trigger must be in [0, 1]")
            grips.append(grip >= .5)
            for key in ("b", "y"):
                value = button.get(key, False)
                if not isinstance(value, bool):
                    raise ValueError(f"button {key} must be bool")
                stop = stop or value
        enable = all(grips)
    monotonic = decoded.get("t_capture_monotonic_ns")
    if monotonic is not None:
        monotonic = _integer(monotonic, "t_capture_monotonic_ns")
        if monotonic < 0:
            raise ValueError("t_capture_monotonic_ns must be non-negative")
    return PoseMessage(
        seq=sequence,
        t_capture_s=_finite(_require(decoded, "t_capture"), "t_capture"),
        t_capture_monotonic_ns=monotonic,
        ee_frame=str(ee_frame),
        left=_pose(_require(decoded, "left"), "left"),
        right=_pose(_require(decoded, "right"), "right"),
        hmd=None if head is None else _pose(head, head_key),
        enable=enable,
        stop=stop,
        arms=parse_arm_observation(decoded.get("arms"), _finite(decoded["t_capture"], "t_capture")),
    )


def _rotate(wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    w, axis = wxyz[0], np.asarray(wxyz[1:])
    twice = 2.0 * np.cross(axis, vector)
    return vector + w * twice + np.cross(axis, twice)


def compose(pose: Pose, offset: Pose) -> Pose:
    """``T_pose · T_offset``: apply a fixed child transform expressed in ``pose``'s frame."""
    return Pose(
        pose.position + _rotate(pose.wxyz, offset.position),
        _multiply_wxyz(pose.wxyz, offset.wxyz),
    )


class ZmqPoseSubscriber:
    """Subscribe to the HMD pose stream and hand out :class:`TrackerSample` values.

    The socket sets ``zmq.CONFLATE``: the IK worker downstream is latest-only
    (:class:`igris_ik.realtime.mailbox.LatestSampleMailbox`), so a receive queue would only
    turn a momentary stall into a growing delay behind live controller motion. CONFLATE keeps
    exactly one message, so a stall costs skipped sequence numbers instead of latency. It is
    set before ``connect`` because ZeroMQ only applies it at connection time, and it rules out
    multi-part messages -- which this single-frame schema never uses.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        tcp_offset: Pose | None = None,
        head_default: Pose,
        torso_default: Pose | None = None,
        recv_timeout_ms: int = 500,
    ) -> None:
        import zmq

        if tcp_offset is not None and not isinstance(tcp_offset, Pose):
            raise ValueError("tcp_offset must be a Pose or None")
        if not isinstance(head_default, Pose):
            raise ValueError("head_default must be a Pose")
        if torso_default is not None and not isinstance(torso_default, Pose):
            raise ValueError("torso_default must be a Pose or None")
        timeout = int(recv_timeout_ms)
        if timeout <= 0:
            raise ValueError("recv_timeout_ms must be a positive integer")
        self.endpoint = str(endpoint)
        self.tcp_offset = tcp_offset
        self.head_default = head_default
        self.torso_default = torso_default
        self.received_messages = 0
        self.dropped_out_of_order = 0
        self.dropped_malformed = 0
        self.stream_resets = 0
        self.latency_estimate_s: float | None = None
        self.last_message: PoseMessage | None = None
        self._last_sequence = -1
        self._first_capture_s: float | None = None
        self._gap_since_accept = False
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

    def receive(self, reference: RobotConfiguration) -> TrackerSample | None:
        """Return the newest sample, or ``None`` on timeout, garbage, or an old sequence.

        The stream is a trust boundary: one corrupt or truncated frame is a reason to skip a
        tick and count it in ``dropped_malformed``, never to end a tracking session. Only a
        socket-level ``zmq.ZMQError`` propagates.

        A sequence number that goes *backwards* is only stale inside a live stream. After a
        receive timeout, or a fall of more than :data:`SEQUENCE_RESET_GAP`, it is a restarted
        publisher (a relaunched headset app counts from 1 again): the baseline and the
        ``motion_time_s`` origin are reset, the frame is accepted, and ``stream_resets``
        counts it. Without that a restart would drop every frame forever.
        """
        import zmq

        if not isinstance(reference, RobotConfiguration):
            raise ValueError("reference must be a RobotConfiguration")
        try:
            payload = self._socket.recv()
        except zmq.Again:
            self._gap_since_accept = True
            return None
        received_at_s = time.monotonic()
        self.received_messages += 1
        try:
            message = parse_pose_message(payload)
        except ValueError:
            self.dropped_malformed += 1
            return None
        # Wall-clock difference: only meaningful while the HMD and this host share a clock.
        self.latency_estimate_s = time.time() - message.t_capture_s
        if message.seq <= self._last_sequence:
            if not (
                self._gap_since_accept
                or message.seq < self._last_sequence - SEQUENCE_RESET_GAP
            ):
                self.dropped_out_of_order += 1
                return None
            self.stream_resets += 1
            self._first_capture_s = None
        self._last_sequence = message.seq
        self.last_message = message
        self._gap_since_accept = False
        if self._first_capture_s is None:
            self._first_capture_s = message.t_capture_s
        return TrackerSample(
            sequence=message.seq,
            captured_at_s=received_at_s,
            motion_time_s=max(0.0, message.t_capture_s - self._first_capture_s),
            targets=self.targets(message),
            reference=reference,
        )

    def targets(self, message: PoseMessage) -> UpperBodyTargets:
        """Map one message onto robot-side targets: TCP offset and the head fallback.

        The HMD is an orientation sensor: only its rotation is used, on top of the fixed
        default position of whichever frame it drives. With ``torso_default`` given (the
        ``third_keypoint="torso"`` setup) the same rotation is also handed to the torso
        target, which is the one the solver reads there -- and the head target is then not a
        goal at all, so it carries the stream's own head *position*, which is what the
        body-relative retargeting (:class:`~igris_ik.realtime.retarget.DeltaCalibration`)
        measures the hands against.
        """
        left = message.left
        right = message.right
        wxyz = None if message.hmd is None else message.hmd.wxyz
        head = (
            self.head_default
            if wxyz is None
            else Pose(
                message.hmd.position if self.torso_default is not None
                else self.head_default.position,
                wxyz,
            )
        )
        torso = (
            None
            if self.torso_default is None
            else self.torso_default
            if wxyz is None
            else Pose(self.torso_default.position, wxyz)
        )
        return UpperBodyTargets(
            left=self._hand(left), right=self._hand(right), head=head, torso=torso
        )

    def _hand(self, pose: Pose) -> Pose:
        return pose if self.tcp_offset is None else compose(pose, self.tcp_offset)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._socket.close(0)
        self._context.term()
