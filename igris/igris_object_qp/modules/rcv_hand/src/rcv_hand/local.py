"""Robot-PC client for the existing hand daemon; never owns a serial device."""

from __future__ import annotations

from collections.abc import Mapping
import json
import socket
from typing import Any

from .device import HandConnectionError, HandTransportError
from .remote import HandRpcError, SshHandTransport, _ERROR_TYPES


class LocalHandTransport(SshHandTransport):
    """Reuse the hand RPC vocabulary over a local Unix socket, without SSH."""

    def __init__(
        self, *, socket_path: str = "/tmp/igris-hand.sock", request_timeout_s: float = 10.0
    ) -> None:
        super().__init__(
            host="local", socket_path=socket_path, request_timeout_s=request_timeout_s
        )
        self._socket: socket.socket | None = None
        self._stream: Any | None = None

    @property
    def is_open(self) -> bool:
        return self._socket is not None

    def connect(self) -> None:
        if self.is_open:
            return
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self.request_timeout_s)
        try:
            connection.connect(self.socket_path)
            self._stream = connection.makefile("rb")
            self._socket = connection
            self._call("state", {})
        except BaseException:
            connection.close()
            self.close()
            raise

    def _drop_connection(self) -> None:
        stream, self._stream = self._stream, None
        connection, self._socket = self._socket, None
        if stream is not None:
            stream.close()
        if connection is not None:
            connection.close()

    def close(self) -> None:
        with self._request_lock:
            self._drop_connection()

    def _call(self, method: str, params: Mapping[str, Any]) -> Any:
        with self._request_lock:
            if self._socket is None or self._stream is None:
                raise HandConnectionError("local hand transport is not connected")
            self._request_id += 1
            request = {"id": self._request_id, "method": method, "params": dict(params)}
            try:
                self._socket.sendall((json.dumps(request) + "\n").encode("utf-8"))
                response = self._stream.readline()
                if not response:
                    raise HandTransportError("local hand daemon closed the connection")
                decoded = json.loads(response)
                if not isinstance(decoded, dict) or decoded.get("id") != self._request_id:
                    raise HandTransportError("local hand daemon response ID mismatch")
            except (OSError, ValueError, HandTransportError) as exc:
                # A late response after timeout cannot be reused for the next request.
                self._drop_connection()
                raise HandTransportError(f"local hand RPC {method} failed: {exc}") from exc
            if not decoded.get("ok", False):
                error = decoded.get("error", {})
                if not isinstance(error, dict):
                    error = {}
                error_cls = _ERROR_TYPES.get(error.get("type"), HandRpcError)
                raise error_cls(error.get("message", "hand daemon rejected request"))
            return self._normalise_result(method, decoded.get("result"))
