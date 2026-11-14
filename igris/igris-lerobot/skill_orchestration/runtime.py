"""Causal skill dispatcher. This module has no robot or network transport."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Mapping

import numpy as np

from .motion import CommandLimiter, JointMove


class Phase(StrEnum):
    ALIGN_PICK = "ALIGN_PICK"
    PICK = "PICK_ACT"
    CARRY = "CARRY_TO_PLACE"
    PLACE = "PLACE_ACT"
    RETURN = "RETURN_HOME"
    DONE = "DONE"
    HOLD = "HOLD"


@dataclass
class Observation:
    timestamp: float
    q: np.ndarray
    images: Mapping = field(default_factory=dict)
    grasp_confirmed: bool | None = None
    release_confirmed: bool | None = None


@dataclass
class SkillCommand:
    timestamp: float
    phase: str
    joints: np.ndarray
    reason: str
    readiness_score: float | None = None
    physical_execution_ready: bool = False


class SkillExecutor:
    """ALIGN → PICK → CARRY → PLACE → RETURN, with measured entry guards.

    Contact gates default to required. Offline diagnostics may explicitly bypass
    missing contact labels, but never make the commands execution-authorized.
    """

    def __init__(self, policies, progress, anchors, joint_limits, *, require_contact=True,
                 cycles=1, max_observation_age=0.25, skill_timeout=40.0):
        if cycles < 1:
            raise ValueError("At least one cycle is required")
        self.policies, self.progress, self.anchors = policies, progress, anchors
        self.require_contact = require_contact
        self.cycles, self.completed_cycles = cycles, 0
        self.max_observation_age, self.skill_timeout = max_observation_age, skill_timeout
        self.limiter = CommandLimiter(joint_limits)
        self.phase = None
        self.started_at = self.last_timestamp = None
        self.last_observation = None
        self.move = None
        self.dwell_since = None
        self.events = []
        self.reason = "not started"

    def _command_anchor(self, key):
        return np.asarray(self.anchors["entry_terminal_envelopes"][key]["command"]["median"], dtype=float)

    def start(self, observation):
        if self.phase is not None:
            raise RuntimeError("Executor already started; create a new execution for another session")
        q = np.asarray(observation.q, dtype=float)
        if not np.isfinite(observation.timestamp):
            raise ValueError("Nonfinite observation timestamp")
        self.limiter.reset(q)
        self.last_timestamp = float(observation.timestamp)
        self.last_observation = q.copy()
        self._enter_joint(Phase.ALIGN_PICK, observation.timestamp)

    def _enter_joint(self, phase, now):
        self.policies.deactivate()
        if phase == Phase.ALIGN_PICK:
            target = self._command_anchor("pick_entry")
            target[0] = self.anchors["waist_yaw_command_rad"]["pick"]
            name = "initial"
        elif phase == Phase.CARRY:
            target = self._command_anchor("place_entry")
            target[3:] = self.anchors["carry_arm_command_rad"]
            target[0] = self.anchors["waist_yaw_command_rad"]["place"]
            name = "transfer"
        elif phase == Phase.RETURN:
            target = self._command_anchor("neutral_return")
            target[0] = self.anchors["waist_yaw_command_rad"]["neutral"]
            name = "return"
        else:
            raise ValueError(phase)
        self.move = JointMove.start(self.limiter.q, target, now,
                                   minimum_duration=self.anchors["bridges"][name]["duration_s_median"])
        self._transition(phase, now, "bounded joint trajectory")

    def _transition(self, phase, now, reason):
        self.events.append({"time": float(now), "from": self.phase, "to": phase, "reason": reason})
        self.phase, self.started_at, self.reason = phase, float(now), reason
        self.dwell_since = None

    def _sustained(self, condition, now, dwell):
        if not condition:
            self.dwell_since = None
            return False
        if self.dwell_since is None:
            self.dwell_since = now
        return now - self.dwell_since >= dwell - 1e-6

    def _hold(self, now, reason):
        if self.move is not None:
            self.move.cancel()
        self.policies.deactivate()
        self._transition(Phase.HOLD, now, reason)
        return SkillCommand(float(now), self.phase, self.limiter.q.copy(), reason)

    def cancel(self, now):
        if self.phase is None:
            raise RuntimeError("Executor has not started")
        return self._hold(now, "cancelled by caller")

    def tick(self, observation, *, now=None):
        if self.phase is None:
            self.start(observation)
            clock = observation.timestamp if now is None else now
            if not np.isfinite(clock) or not 0 <= clock - observation.timestamp <= self.max_observation_age:
                return self._hold(observation.timestamp, "stale initial observation")
            return SkillCommand(observation.timestamp, self.phase, self.limiter.q.copy(), self.reason)
        now = observation.timestamp if now is None else now
        if self.phase in (Phase.HOLD, Phase.DONE):
            return SkillCommand(float(now), self.phase, self.limiter.q.copy(), self.reason)
        q = np.asarray(observation.q, dtype=float)
        if q.shape != (17,) or not np.isfinite(q).all() or not np.isfinite([now, observation.timestamp]).all():
            return self._hold(self.last_timestamp, "invalid observation")
        dt = observation.timestamp - self.last_timestamp
        if not 0 < dt <= self.max_observation_age or not 0 <= now - observation.timestamp <= self.max_observation_age:
            return self._hold(now, "stale or nonmonotonic observation")
        dq = (q - self.last_observation) / dt
        self.last_timestamp, self.last_observation = observation.timestamp, q.copy()
        if observation.timestamp - self.started_at > self.skill_timeout:
            return self._hold(now, f"{self.phase} timed out")
        score = None
        if self.phase in (Phase.ALIGN_PICK, Phase.CARRY):
            skill = "pick" if self.phase == Phase.ALIGN_PICK else "place"
            ready = self.move.done(now) and self.progress.entry_ready(skill, q, dq)
            if self._sustained(ready, now, 0.2):
                self.policies.activate(skill)
                self._transition(Phase.PICK if skill == "pick" else Phase.PLACE, now, "measured entry pose settled")
                target = self.limiter.q.copy()
            else:
                target = self.move.poll(now)
        elif self.phase in (Phase.PICK, Phase.PLACE):
            skill = "pick" if self.phase == Phase.PICK else "place"
            score = self.progress.score(skill, q, dq, now - self.started_at)
            confirmed = observation.grasp_confirmed if skill == "pick" else observation.release_confirmed
            contact_gate = confirmed is True or (confirmed is None and not self.require_contact)
            complete = score >= self.progress.threshold(skill) and contact_gate
            if self._sustained(complete, now, self.progress.dwell_s(skill)):
                self._enter_joint(Phase.CARRY if skill == "pick" else Phase.RETURN, now)
                target = self.limiter.q.copy()
            else:
                if not contact_gate and score >= self.progress.threshold(skill):
                    self.reason = f"posture ready; awaiting {skill} object/contact evidence"
                try:
                    target = self.policies.act(skill, q, observation.images)
                except (ValueError, RuntimeError, KeyError, OSError) as error:
                    return self._hold(now, f"ACT inference failed: {type(error).__name__}: {error}")
        elif self.phase == Phase.RETURN:
            envelope = self.anchors["entry_terminal_envelopes"]["neutral_return"]["observation"]
            center = np.asarray(envelope["median"])
            tolerance = np.maximum(np.asarray(envelope["p99"]) - np.asarray(envelope["p01"]), 0.08)
            ready = self.move.done(now) and np.all(np.abs(q - center) <= tolerance) and np.max(np.abs(dq)) < 0.15
            if self._sustained(ready, now, 0.2):
                self.completed_cycles += 1
                if self.completed_cycles >= self.cycles:
                    self._transition(Phase.DONE, now, "neutral return settled")
                else:
                    self._enter_joint(Phase.ALIGN_PICK, now)
            target = self.move.poll(now)
        else:
            raise RuntimeError(self.phase)
        try:
            command = self.limiter.step(target, dt)
        except (ValueError, RuntimeError) as error:
            return self._hold(now, f"command rejected: {error}")
        return SkillCommand(float(now), self.phase, command, self.reason, score)
