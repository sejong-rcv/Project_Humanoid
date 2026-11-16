"""Nonblocking, process-safe latest-value JSON transport."""
from __future__ import annotations

import json
import multiprocessing


class LatestPacket:
    """One complete latest JSON object in anonymous shared memory.

    The object is pickleable for ``multiprocessing`` spawn children.  Reads and
    writes never wait for the interprocess lock: ``False`` from :meth:`write`
    or ``None`` from :meth:`read` means the caller should try again later (and a
    reader may retain its cached packet).  There is intentionally no queue and
    therefore no backlog.
    """

    def __init__(self, ctx=None, capacity: int = 16384) -> None:
        if (
            isinstance(capacity, bool)
            or not isinstance(capacity, int)
            or capacity <= 0
        ):
            raise ValueError("capacity must be a positive integer")
        context = multiprocessing.get_context() if ctx is None else ctx
        self.capacity = capacity
        self._buffer = context.RawArray("B", capacity)
        self._length = context.RawValue("Q", 0)
        self._lock = context.Lock()

    def write(self, packet: dict) -> bool:
        """Serialize and atomically overwrite the latest packet, without waiting."""

        if not isinstance(packet, dict):
            raise TypeError("packet must be a dict")
        # Serialization and all validation happen outside the critical section.
        encoded = json.dumps(
            packet, allow_nan=False, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        if len(encoded) > self.capacity:
            raise ValueError(
                f"serialized packet is {len(encoded)} bytes; capacity is {self.capacity}"
            )
        if not self._lock.acquire(False):
            return False
        try:
            self._buffer[: len(encoded)] = encoded
            self._length.value = len(encoded)
        finally:
            self._lock.release()
        return True

    def read(self) -> dict | None:
        """Return an atomic snapshot, or ``None`` when empty or currently busy."""

        if not self._lock.acquire(False):
            return None
        try:
            length = int(self._length.value)
            if length == 0:
                return None
            encoded = bytes(self._buffer[:length])
        finally:
            self._lock.release()
        value = json.loads(encoded.decode("utf-8"))
        if not isinstance(value, dict):  # Defensive invariant for corrupted state.
            raise ValueError("shared packet is not a JSON object")
        return value


__all__ = ["LatestPacket"]
