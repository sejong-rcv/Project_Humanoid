"""Publisher-free latest-only LowState monitor."""

from __future__ import annotations

import threading
from typing import Any

from igris_pyroki.robot.types import LowStateSnapshot


class ReadOnlyRobotStateMonitor:
    """Receive LowState through an existing transport without starting a writer."""

    def __init__(self, transport: Any) -> None:
        if not hasattr(transport, "start") or not hasattr(transport, "close"):
            raise ValueError("transport must provide start and close")
        self.transport = transport
        self._lock = threading.Lock()
        self._latest: LowStateSnapshot | None = None
        self._started = False
        self._closed = False

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("monitor is closed")
        if self._started:
            return
        self.transport.start(lambda _command: None, self._receive_lowstate)
        self._started = True

    def _receive_lowstate(self, state: LowStateSnapshot) -> None:
        if not isinstance(state, LowStateSnapshot):
            raise ValueError("state must be a LowStateSnapshot")
        with self._lock:
            if not self._closed:
                self._latest = state

    def latest_lowstate(self) -> LowStateSnapshot | None:
        with self._lock:
            return self._latest

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.transport.close()
