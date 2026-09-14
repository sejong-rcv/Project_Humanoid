from __future__ import annotations

from collections import deque
from collections.abc import Callable
import logging
from pathlib import Path
import socket
import threading

from .pyroki_protocol import (
    ControlMessage,
    ProtocolError,
    StateMessage,
    TargetMessage,
    parse_worker_response,
)


LOG = logging.getLogger(__name__)
ControlPair = tuple[StateMessage | None, ControlMessage]


class PyrokiLink:
    def __init__(
        self,
        socket_path: Path,
        *,
        retry_seconds: float = 1.0,
        socket_timeout: float = 0.25,
    ):
        self.socket_path = Path(socket_path)
        self.retry_seconds = float(retry_seconds)
        self.socket_timeout = float(socket_timeout)
        self._condition = threading.Condition()
        self._socket: socket.socket | None = None
        self._pending_state: StateMessage | None = None
        self._controls: deque[ControlPair] = deque()
        self._reader_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._on_target: Callable[[TargetMessage], None] | None = None

    @property
    def connected(self) -> bool:
        with self._condition:
            return self._socket is not None

    def start(self, on_target: Callable[[TargetMessage], None]) -> None:
        if not callable(on_target):
            raise ValueError("on_target must be callable")
        with self._condition:
            if self._reader_thread is not None:
                return
            self._on_target = on_target
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                name="pyroki-unix-reader",
                daemon=True,
            )
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="pyroki-unix-writer",
                daemon=True,
            )
            reader = self._reader_thread
            writer = self._writer_thread
        reader.start()
        writer.start()

    def send_state(self, message: StateMessage) -> None:
        message.to_json_line()
        with self._condition:
            self._pending_state = message
            self._condition.notify_all()

    def send_control(self, message: ControlMessage) -> None:
        message.to_json_line()
        with self._condition:
            if self._socket is None:
                raise RuntimeError("PyRoki worker is not connected")
            self._controls.append((self._pending_state, message))
            self._pending_state = None
            self._condition.notify_all()

    def _set_socket(self, connection: socket.socket) -> None:
        with self._condition:
            self._socket = connection
            self._condition.notify_all()

    def _disconnect(self, connection: socket.socket | None) -> None:
        with self._condition:
            if connection is not None and self._socket is connection:
                self._socket = None
                self._condition.notify_all()
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                connection.close()
            except OSError:
                pass

    def _reader_loop(self) -> None:
        while not self._stop.is_set():
            connection: socket.socket | None = None
            try:
                connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                connection.settimeout(self.socket_timeout)
                connection.connect(str(self.socket_path))
                self._set_socket(connection)
                buffer = b""
                while not self._stop.is_set():
                    try:
                        chunk = connection.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        raw, buffer = buffer.split(b"\n", 1)
                        try:
                            target = parse_worker_response(raw.decode() + "\n")
                        except (ProtocolError, UnicodeDecodeError) as exc:
                            LOG.warning("ignored invalid PyRoki target: %s", exc)
                            continue
                        callback = self._on_target
                        if callback is not None:
                            callback(target)
            except OSError:
                pass
            finally:
                self._disconnect(connection)
            self._stop.wait(self.retry_seconds)

    def _send(self, connection: socket.socket, message: StateMessage | ControlMessage) -> bool:
        try:
            connection.sendall(message.to_json_line().encode())
            return True
        except OSError:
            self._disconnect(connection)
            return False

    def _clear_state_if_current(self, state: StateMessage) -> None:
        with self._condition:
            if self._pending_state is state:
                self._pending_state = None

    def _complete_control(self, pair: ControlPair) -> None:
        with self._condition:
            if self._controls and self._controls[0] is pair:
                self._controls.popleft()

    def _writer_loop(self) -> None:
        while not self._stop.is_set():
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop.is_set() or (
                        self._socket is not None
                        and (self._pending_state is not None or self._controls)
                    )
                )
                if self._stop.is_set():
                    return
                connection = self._socket
                pair = self._controls[0] if self._controls else None
                if pair is None:
                    state = self._pending_state
                    control = None
                else:
                    state, control = pair
            if connection is None:
                continue

            if state is not None:
                if not self._send(connection, state):
                    continue
                if pair is None:
                    self._clear_state_if_current(state)

            if control is not None:
                if not self._send(connection, control):
                    continue
                self._complete_control(pair)

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            connection = self._socket
            self._socket = None
            reader = self._reader_thread
            writer = self._writer_thread
            self._condition.notify_all()
        self._disconnect(connection)
        for thread in (reader, writer):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=max(1.0, self.retry_seconds + self.socket_timeout))
