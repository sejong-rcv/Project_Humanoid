"""Clocked, scoped contracts shared by offline/live-ready supervision adapters."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping
import math
import numpy as np


class TextEnum(str, Enum):
    def __str__(self):
        return self.value


class Verdict(TextEnum):
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"


class Custody(TextEnum):
    EMPTY = "EMPTY"
    HELD = "HELD"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Scope:
    cycle: int
    instance: int
    object_id: str | None = None
    slot_id: str | None = None


@dataclass(frozen=True)
class Evidence:
    kind: str
    verdict: Verdict
    observed_at: float
    expires_at: float
    scope: Scope
    reason: str = ""

    def valid(self, now, scope, *, instance=True):
        return (math.isfinite(now) and math.isfinite(self.observed_at) and math.isfinite(self.expires_at)
                and self.observed_at <= now <= self.expires_at
                and self.scope.cycle == scope.cycle
                and (not instance or self.scope.instance == scope.instance)
                and self.scope.object_id == scope.object_id and self.scope.slot_id == scope.slot_id)

    def state(self, now, scope, *, instance=True):
        return self.verdict if self.valid(now, scope, instance=instance) else Verdict.UNKNOWN


@dataclass
class SemanticState:
    evidence: Mapping[str, Evidence] = field(default_factory=dict)
    custody: Custody = Custody.UNKNOWN

    def verdict(self, kind, now, scope, *, instance=True):
        value = self.evidence.get(kind)
        if value is None or value.kind != kind:
            return Verdict.UNKNOWN
        return value.state(now, scope, instance=instance)


@dataclass
class SensorFrame:
    timestamp: float
    q: np.ndarray
    images: Mapping = field(default_factory=dict)
    semantics: SemanticState = field(default_factory=SemanticState)
    valid: bool = True
    reason: str = ""
    command_q: np.ndarray | None = None
    execution_stopped: bool | None = None


@dataclass(frozen=True)
class JointGoal:
    timestamp: float
    expires_at: float
    generation: int
    joints: np.ndarray
    source: str
    stop: bool = False


@dataclass
class SupervisorOutput:
    timestamp: float
    state: str
    goal: JointGoal
    scope: Scope
    reason: str
    completed_cycles: int
    physical_execution_ready: bool = False
