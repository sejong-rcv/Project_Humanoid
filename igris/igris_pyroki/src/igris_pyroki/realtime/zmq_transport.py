"""Optional latest-only ZMQ transport for versioned tracker packets."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock, Thread, Event
import time
from typing import Callable, Protocol

from igris_pyroki.realtime.tracker_packet import (
    TrackerPacket,
    decode_tracker_packet,
    encode_tracker_packet,
)


class _Socket(Protocol):
    def recv(self, flags: object = 0) -> bytes: ...

    def send(self, payload: bytes, flags: object = 0) -> None: ...

    def setsockopt(self, option: object, value: object) -> None: ...

    def connect(self, endpoint: str) -> None: ...

    def bind(self, endpoint: str) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class TrackerReceive:
    """Accepted packet plus timing measured at the robot-side receiver."""

    packet: TrackerPacket
    received_at_ns: int
    bridge_age_ns: int
    session_changed: bool


@dataclass(frozen=True)
class ZmqReceiverStatus:
    """Immutable receiver counters and ordering state."""

    received_packets: int
    rejected_packets: int
    decode_errors: int
    last_sequence: int | None
    session_id: str | None


def _load_zmq() -> object:
    try:
        import zmq
    except ImportError as exc:
        raise RuntimeError(
            "pyzmq is required for tracker transport; install with "
            "pip install -e '.[vr]'"
        ) from exc
    return zmq


class ZmqTrackerPublisher:
    """Single-send publisher with a one-message high-water mark."""

    def __init__(self, endpoint: str, *, socket: _Socket | None = None) -> None:
        self._closed = False
        if socket is None:
            zmq = _load_zmq()
            socket = zmq.Context.instance().socket(zmq.PUB)
            self._dontwait = zmq.DONTWAIT
            options = ((zmq.SNDHWM, 1), (zmq.CONFLATE, 1), (zmq.LINGER, 0))
        else:
            self._dontwait = 1
            options = (("SNDHWM", 1), ("CONFLATE", 1), ("LINGER", 0))
        self._socket = socket
        for option, value in options:
            self._socket.setsockopt(option, value)
        self._socket.bind(endpoint)

    def send(self, packet: TrackerPacket) -> None:
        if not isinstance(packet, TrackerPacket):
            raise ValueError("packet must be a TrackerPacket")
        if self._closed:
            raise RuntimeError("publisher is closed")
        self._socket.send(encode_tracker_packet(packet), flags=self._dontwait)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._socket.close()


class ZmqTrackerReceiver:
    """Threaded receiver that accepts only forward samples per bridge session."""

    def __init__(
        self,
        endpoint: str,
        *,
        socket: _Socket | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._clock_ns = clock_ns
        self._stop = Event()
        self._lock = Lock()
        self._callback: Callable[[TrackerReceive], None] | None = None
        self._thread: Thread | None = None
        self._closed = False
        self._received_packets = 0
        self._rejected_packets = 0
        self._decode_errors = 0
        self._last_sequence: int | None = None
        self._session_id: str | None = None

        if socket is None:
            zmq = _load_zmq()
            socket = zmq.Context.instance().socket(zmq.SUB)
            self._receive_timeout = zmq.Again
            options = (
                (zmq.RCVHWM, 1),
                (zmq.CONFLATE, 1),
                (zmq.LINGER, 0),
                (zmq.RCVTIMEO, 100),
                (zmq.SUBSCRIBE, b""),
            )
        else:
            self._receive_timeout = TimeoutError
            options = (
                ("RCVHWM", 1),
                ("CONFLATE", 1),
                ("LINGER", 0),
                ("RCVTIMEO", 100),
                ("SUBSCRIBE", b""),
            )
        self._socket = socket
        for option, value in options:
            self._socket.setsockopt(option, value)
        self._socket.connect(endpoint)

    def start(self, callback: Callable[[TrackerReceive], None]) -> None:
        if not callable(callback):
            raise ValueError("callback must be callable")
        with self._lock:
            if self._closed:
                raise RuntimeError("receiver is closed")
            if self._thread is not None:
                raise RuntimeError("receiver already started")
            self._callback = callback
            self._thread = Thread(
                target=self._run,
                name="igris-zmq-tracker-receiver",
                daemon=False,
            )
            thread = self._thread
        thread.start()

    def _accept_payload(self, payload: bytes) -> TrackerReceive | None:
        try:
            packet = decode_tracker_packet(payload)
        except ValueError:
            with self._lock:
                self._decode_errors += 1
            return None

        with self._lock:
            session_changed = (
                self._session_id is not None
                and packet.session_id != self._session_id
            )
            if (
                not session_changed
                and self._last_sequence is not None
                and packet.sequence <= self._last_sequence
            ):
                self._rejected_packets += 1
                return None
            self._session_id = packet.session_id
            self._last_sequence = packet.sequence
            self._received_packets += 1
        return TrackerReceive(
            packet=packet,
            received_at_ns=self._clock_ns(),
            bridge_age_ns=packet.sent_timestamp_ns - packet.source_timestamp_ns,
            session_changed=session_changed,
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._socket.recv(flags=0)
            except self._receive_timeout:
                continue
            received = self._accept_payload(payload)
            callback = self._callback
            if received is not None and callback is not None:
                callback(received)

    def status(self) -> ZmqReceiverStatus:
        with self._lock:
            return ZmqReceiverStatus(
                received_packets=self._received_packets,
                rejected_packets=self._rejected_packets,
                decode_errors=self._decode_errors,
                last_sequence=self._last_sequence,
                session_id=self._session_id,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            thread = self._thread
        self._socket.close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
            if thread.is_alive():
                raise RuntimeError("tracker receiver thread did not stop")
