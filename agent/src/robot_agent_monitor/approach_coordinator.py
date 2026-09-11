"""Deterministic VLA stop coordination and Agent-facing queries."""

from __future__ import annotations

import math
from dataclasses import replace
from threading import Condition
from typing import Protocol

from .approach_config import APPROACH_DEMO_CONFIG, ApproachConfig
from .approach_contracts import (
    ApproachEvidenceItem,
    ApproachPhase,
    ApproachReason,
    ApproachSample,
    ApproachSnapshot,
    StopTicket,
    VlaStatus,
)
from .approach_monitor import ApproachMonitor


class VlaLifecycleAdapter(Protocol):
    def request_stop(self, event_id: str, deadline_t_s: float) -> StopTicket:
        raise NotImplementedError

    def get_status(self, ticket: StopTicket, now_t_s: float) -> VlaStatus:
        raise NotImplementedError


class SimulatedVlaAdapter:
    """Virtual-time VLA lifecycle used only by synthetic and JSONL replays."""

    def __init__(self, schedule: tuple[tuple[float, VlaStatus], ...]) -> None:
        if not schedule:
            raise ValueError("schedule must contain at least one status")
        previous_t_s: float | None = None
        normalized: list[tuple[float, VlaStatus]] = []
        for t_s, status in schedule:
            if (
                isinstance(t_s, bool)
                or not isinstance(t_s, (int, float))
                or not math.isfinite(t_s)
                or t_s < 0
            ):
                raise ValueError("schedule times must be finite and non-negative")
            if previous_t_s is not None and t_s <= previous_t_s:
                raise ValueError("schedule times must be strictly increasing")
            if not isinstance(status, VlaStatus):
                raise ValueError("schedule statuses must be VlaStatus values")
            normalized.append((float(t_s), status))
            previous_t_s = float(t_s)
        self._schedule = tuple(normalized)
        self._tickets: dict[str, StopTicket] = {}

    @property
    def request_count(self) -> int:
        return len(self._tickets)

    @property
    def requested_event_ids(self) -> tuple[str, ...]:
        return tuple(self._tickets)

    def request_stop(self, event_id: str, deadline_t_s: float) -> StopTicket:
        if not event_id:
            raise ValueError("event_id must not be empty")
        if not math.isfinite(deadline_t_s) or deadline_t_s < 0:
            raise ValueError("deadline must be finite and non-negative")
        existing = self._tickets.get(event_id)
        if existing is not None:
            if existing.deadline_t_s != deadline_t_s:
                raise ValueError("deadline changed for an existing stop event")
            return existing
        ticket = StopTicket(
            ticket_id=f"sim-stop:{event_id}",
            event_id=event_id,
            deadline_t_s=deadline_t_s,
        )
        self._tickets[event_id] = ticket
        return ticket

    def get_status(self, ticket: StopTicket, now_t_s: float) -> VlaStatus:
        if self._tickets.get(ticket.event_id) != ticket:
            raise ValueError("stop ticket was not issued by this adapter")
        if not math.isfinite(now_t_s) or now_t_s < 0:
            raise ValueError("now_t_s must be finite and non-negative")
        current = self._schedule[0][1]
        for scheduled_t_s, status in self._schedule:
            if scheduled_t_s > now_t_s:
                break
            current = status
        return current


class ApproachCoordinator:
    def __init__(
        self,
        adapter: VlaLifecycleAdapter,
        config: ApproachConfig = APPROACH_DEMO_CONFIG,
    ) -> None:
        self.adapter = adapter
        self.config = config
        self.monitor = ApproachMonitor(config)
        self._ticket: StopTicket | None = None
        self._latest_snapshot: ApproachSnapshot | None = None
        self._latest_event: ApproachSnapshot | None = None
        self._events: dict[str, ApproachSnapshot] = {}
        self._condition = Condition()

    def process(self, sample: ApproachSample) -> ApproachSnapshot:
        with self._condition:
            effective_sample = sample
            if self._ticket is not None:
                status = self.adapter.get_status(self._ticket, sample.t_s)
                effective_sample = replace(sample, vla_status=status)
                if status is VlaStatus.STOP_FAILED:
                    snapshot = self.monitor.latch_lifecycle_failure(
                        effective_sample,
                        ApproachReason.VLA_STOP_FAILED,
                        self._ticket,
                    )
                    return self._publish(snapshot)
                if (
                    sample.t_s >= self._ticket.deadline_t_s
                    and status is not VlaStatus.STOPPED
                ):
                    snapshot = self.monitor.latch_lifecycle_failure(
                        effective_sample,
                        ApproachReason.VLA_STOP_TIMEOUT,
                        self._ticket,
                    )
                    return self._publish(snapshot)

            snapshot = self.monitor.evaluate(effective_sample, self._ticket)
            if (
                snapshot.phase is ApproachPhase.APPROACH_READY
                and self._ticket is None
            ):
                assert snapshot.event_id is not None
                self._ticket = self.adapter.request_stop(
                    snapshot.event_id,
                    sample.t_s + self.config.vla_stop_timeout_s,
                )
            return self._publish(snapshot)

    def get_approach_snapshot(self) -> ApproachSnapshot | None:
        with self._condition:
            return self._latest_snapshot

    def wait_for_approach_event(
        self, timeout_s: float
    ) -> ApproachSnapshot | None:
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and non-negative")
        with self._condition:
            if self._latest_event is not None:
                return self._latest_event
            self._condition.wait_for(
                lambda: self._latest_event is not None, timeout=timeout_s
            )
            return self._latest_event

    def get_approach_evidence(
        self, event_id: str
    ) -> tuple[ApproachEvidenceItem, ...]:
        with self._condition:
            try:
                return self._events[event_id].evidence
            except KeyError:
                raise KeyError(f"unknown approach event: {event_id}") from None

    def _publish(self, snapshot: ApproachSnapshot) -> ApproachSnapshot:
        self._latest_snapshot = snapshot
        event_id = snapshot.event_id
        if event_id is not None and event_id not in self._events:
            self._events[event_id] = snapshot
            self._latest_event = snapshot
            self._condition.notify_all()
        return snapshot
