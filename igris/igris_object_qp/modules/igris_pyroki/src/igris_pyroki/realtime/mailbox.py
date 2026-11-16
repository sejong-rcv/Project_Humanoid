"""A blocking capacity-one mailbox that always retains the newest sample."""

from __future__ import annotations

from threading import Condition

from igris_pyroki.realtime.types import TrackerSample


class LatestSampleMailbox:
    """Decouple producers from consumers without accumulating stale input."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._sample: TrackerSample | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def pending_count(self) -> int:
        with self._condition:
            return int(self._sample is not None)

    def publish(self, sample: TrackerSample) -> bool:
        if not isinstance(sample, TrackerSample):
            raise ValueError("sample must be a TrackerSample")
        with self._condition:
            if self._closed:
                raise RuntimeError("mailbox is closed")
            overwritten = self._sample is not None
            self._sample = sample
            self._condition.notify()
            return overwritten

    def take(self) -> TrackerSample | None:
        with self._condition:
            while self._sample is None and not self._closed:
                self._condition.wait()
            sample = self._sample
            self._sample = None
            return sample

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
