"""Typed boundary shared by the Stage-A executive and its adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class StageAStep(StrEnum):
    IDLE = "IDLE"
    PREPARE_HANDS = "PREPARE_HANDS"
    OBSERVE = "OBSERVE"
    VLA_APPROACH = "VLA_APPROACH"
    GRASP = "GRASP"
    LIFT = "LIFT"
    HOLD = "HOLD"
    SETDOWN = "SETDOWN"
    DONE = "DONE"


class StageAStatus(StrEnum):
    RUNNING = "RUNNING"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    SAFETY_STOPPED = "SAFETY_STOPPED"
    ABORTED = "ABORTED"
    SUCCEEDED = "SUCCEEDED"


class StepOutcome(StrEnum):
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"
    TIMEOUT = "TIMEOUT"
    SAFETY_STOPPED = "SAFETY_STOPPED"
    SUCCEEDED = "SUCCEEDED"


class ActuationAuthority(StrEnum):
    NONE = "NONE"


class RecoveryDecision(StrEnum):
    RETRY = "RETRY"
    REOBSERVE = "REOBSERVE"
    SETDOWN = "SETDOWN"
    ABORT = "ABORT"


@dataclass(frozen=True, slots=True)
class StepResult:
    outcome: StepOutcome
    source_reason: str
    evidence: tuple["StageAEvidenceItem", ...] = ()


@dataclass(frozen=True, slots=True)
class StageAEvidenceItem:
    rule: str
    values: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {"rule": self.rule, "values": self.values}


@dataclass(frozen=True, slots=True)
class StageASnapshot:
    run_id: str
    seq: int
    t_s: float
    phase: StageAStep
    status: StageAStatus
    active_skill: str
    primary_reason: str
    event_id: str
    source_reason: str | None = None
    recovery_options: tuple[RecoveryDecision, ...] = ()
    uncertain: bool = False
    uncertainty_reasons: tuple[str, ...] = ()
    evidence: tuple[StageAEvidenceItem, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "output_schema_version": "0.1",
            "executive_kind": "STAGE_A_FIXED_PATH",
            "executive_version": "0.1.0",
            "run_id": self.run_id,
            "seq": self.seq,
            "t_s": self.t_s,
            "phase": self.phase.value,
            "status": self.status.value,
            "active_skill": self.active_skill,
            "primary_reason": self.primary_reason,
            "source_reason": self.source_reason,
            "event_id": self.event_id,
            "recovery_options": [item.value for item in self.recovery_options],
            "uncertain": self.uncertain,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "evidence": [item.to_dict() for item in self.evidence],
        }
