"""Causal task supervisor. Outputs goals only; never connects to robot hardware."""

from dataclasses import dataclass
import math
import numpy as np

from .contracts import JointGoal, Scope, SupervisorOutput, TextEnum, Verdict
from .motion import JointMove


class State(TextEnum):
    WAIT_SOURCE = "WAIT_SOURCE"
    WAIT_SPACE = "WAIT_SPACE"
    ALIGN_PICK = "ALIGN_PICK"
    PICK_ACT = "PICK_ACT"
    VERIFY_GRASP = "VERIFY_GRASP"
    CARRY_TO_PLACE = "CARRY_TO_PLACE"
    PLACE_ACT = "PLACE_ACT"
    VERIFY_RELEASE = "VERIFY_RELEASE"
    RETURN_HOME = "RETURN_HOME"
    STOPPING = "STOPPING"
    GO_HOME = "GO_HOME"
    STOPPED_HOME = "STOPPED_HOME"
    HOLD_LOADED = "HOLD_LOADED"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    WAIT_TARGET = "WAIT_TARGET"
    DONE = "DONE"


@dataclass(frozen=True)
class SupervisorConfig:
    max_sensor_age_s: float = 0.25
    goal_ttl_s: float = 0.20
    entry_dwell_s: float = 0.20
    entry_timeout_s: float = 20.0
    act_timeout_s: float = 45.0
    inference_timeout_s: float = 0.50
    confirmation_timeout_s: float = 3.0
    custody_grace_s: float = 0.55
    reservation_s: float = 40.0
    home_tolerance_rad: float = 0.09
    max_velocity: float = 0.5
    max_acceleration: float = 1.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")


class SupervisedExecutor:
    def __init__(self, policies, progress, anchors, joint_limits, *, object_id="box1",
                 slot_id="slot1", cycles=1, next_targets=None, config=None):
        if cycles is not None and (type(cycles) is not int or cycles < 1):
            raise ValueError("cycles must be a positive integer or None")
        if not object_id or not slot_id:
            raise ValueError("Explicit object and slot identities required")
        self.config = SupervisorConfig() if config is None else config
        self.limits = np.asarray(joint_limits, dtype=float)
        if (self.limits.shape != (17, 2) or not np.isfinite(self.limits).all()
                or np.any(self.limits[:, 0] >= self.limits[:, 1])):
            raise ValueError("Expected finite ordered 17D model limits")
        self.policies, self.progress, self.anchors = policies, progress, anchors
        self.cycles, self.next_targets = cycles, next_targets
        self.scope = Scope(0, 0, object_id, slot_id)
        self.state = State.WAIT_SOURCE
        self.generation = 0
        self.completed_cycles = 0
        self.events = []
        self.reason = "waiting for fresh source, destination and empty-hand evidence"
        self.entered_at = None
        self.last_now = self.last_timestamp = None
        self.last_q = self.command = None
        self.move = None
        self.dwell_since = self.custody_missing_since = None
        self.reserved_until = -math.inf
        self.stop_request = None
        self.force_recovery = False
        self.park_when_empty = True
        self.resume_request = False
        self.last_act_result_at = None
        self.assigned_targets = None
        self.payload_expected = False

    def request_stop(self, reason="operator", park_when_empty=True):
        self.stop_request = str(reason)
        self.park_when_empty = bool(park_when_empty)

    def resume(self):
        if self.state != State.STOPPED_HOME:
            raise RuntimeError("Resume requires a completed empty-hand park")
        self.resume_request = True

    def assign_targets(self, object_id, slot_id):
        if self.state != State.WAIT_TARGET:
            raise RuntimeError("Targets can be assigned only while waiting for a new cycle")
        if not all(isinstance(value, str) and value for value in (object_id, slot_id)):
            raise ValueError("Nonempty object and slot identities required")
        self.assigned_targets = (object_id, slot_id)

    def _transition(self, state, now, reason):
        previous = self.state
        if previous in (State.PICK_ACT, State.PLACE_ACT):
            self.policies.deactivate()
        if self.move is not None:
            self.move.cancel()
        self.move = None
        self.state, self.entered_at, self.reason = state, now, reason
        self.generation += 1
        self.dwell_since = self.custody_missing_since = None
        self.events.append({"time": float(now), "from": str(previous), "to": str(state),
                            "reason": reason, "cycle": self.scope.cycle,
                            "instance": self.scope.instance, "generation": self.generation})

    def _target(self, name):
        target = np.asarray(self.anchors["entry_terminal_envelopes"][name]["command"]["median"], dtype=float).copy()
        if name in ("pick_entry", "place_entry"):
            skill = "pick" if name == "pick_entry" else "place"
            target[0] = self.anchors["waist_yaw_command_rad"][skill]
        else:
            target[0] = self.anchors["waist_yaw_command_rad"]["neutral"]
        if target.shape != (17,) or not np.isfinite(target).all() or np.any(target < self.limits[:, 0]) or np.any(target > self.limits[:, 1]):
            raise ValueError("Posture anchor violates model limits")
        return target

    def _bridge(self, state, name, now, frame, reason):
        initial = self.command if frame.command_q is None else np.asarray(frame.command_q, dtype=float)
        target = self._target(name)
        self._transition(state, now, reason)
        self.move = JointMove.start(initial, target, now, minimum_duration=1.0,
                                    max_velocity=self.config.max_velocity,
                                    max_acceleration=self.config.max_acceleration)

    def _activate(self, skill, now):
        self.scope = Scope(self.scope.cycle, self.scope.instance + 1, self.scope.object_id, self.scope.slot_id)
        self._transition(State.PICK_ACT if skill == "pick" else State.PLACE_ACT, now,
                         f"fresh prerequisites and settled {skill} entry")
        self.policies.activate(skill)
        self.last_act_result_at = now

    def _stop(self, now, reason, *, recovery=False):
        self.force_recovery = self.force_recovery or recovery
        if self.state != State.STOPPING:
            self._transition(State.STOPPING, now, reason)

    def _sustained(self, condition, now, duration):
        if not condition:
            self.dwell_since = None
            return False
        if self.dwell_since is None:
            self.dwell_since = now
        return now - self.dwell_since >= duration - 1e-9

    def _custody_guard(self, held, now):
        if held == Verdict.CONFIRMED:
            self.custody_missing_since = None
        elif held == Verdict.REJECTED:
            self._stop(now, "carried object lost; recovery required", recovery=True)
        else:
            if self.custody_missing_since is None:
                self.custody_missing_since = now
            if now - self.custody_missing_since >= self.config.custody_grace_s:
                self._stop(now, "carried object evidence expired", recovery=True)

    def _empty_guard(self, empty, now):
        if empty == Verdict.CONFIRMED:
            self.custody_missing_since = None
        elif empty == Verdict.REJECTED:
            self._stop(now, "hands are no longer empty before pick")
        else:
            if self.custody_missing_since is None:
                self.custody_missing_since = now
            if now - self.custody_missing_since >= self.config.custody_grace_s:
                self._stop(now, "empty-hand evidence expired before pick", recovery=True)

    def _next_cycle(self, now):
        if self.cycles is not None and self.completed_cycles >= self.cycles:
            self._transition(State.DONE, now, "requested cycles complete")
            return
        next_cycle = self.scope.cycle + 1
        targets = self.assigned_targets
        if targets is None and self.next_targets is not None:
            targets = self.next_targets(next_cycle)
        if targets is None:
            if self.state != State.WAIT_TARGET:
                self._transition(State.WAIT_TARGET, now, "next object and free destination must be assigned")
            return
        if not isinstance(targets, (tuple, list)) or len(targets) != 2 or not all(isinstance(t, str) and t for t in targets):
            raise ValueError("next_targets must return object_id, slot_id or None")
        self.scope = Scope(next_cycle, 0, *targets)
        self.assigned_targets = None
        self.reserved_until = -math.inf
        self._transition(State.WAIT_SOURCE, now, "new cycle requires new evidence")

    def tick(self, frame, now=None):
        now = float(frame.timestamp if now is None else now)
        if not math.isfinite(now) or (self.last_now is not None and now <= self.last_now):
            raise ValueError("Supervisor clock must increase monotonically")
        self.last_now = now
        if self.entered_at is None:
            self.entered_at = now
        q = np.asarray(frame.q, dtype=float)
        valid = (frame.valid and q.shape == (17,) and np.isfinite(q).all()
                 and math.isfinite(frame.timestamp) and 0 <= now - frame.timestamp <= self.config.max_sensor_age_s)
        if frame.command_q is not None:
            cq = np.asarray(frame.command_q, dtype=float)
            valid = valid and cq.shape == (17,) and np.isfinite(cq).all()
        new_measurement = valid and (self.last_timestamp is None or frame.timestamp > self.last_timestamp)
        if self.command is None:
            # A stop goal cannot manufacture a new posture from malformed input.
            initial = frame.command_q if frame.command_q is not None else q
            initial = np.asarray(initial, dtype=float)
            if initial.shape != (17,) or not np.isfinite(initial).all():
                raise ValueError("A finite initial command/observation is required")
            self.command = initial.copy()
        dq = np.zeros(17)
        if new_measurement:
            if self.last_timestamp is not None:
                dq = (q - self.last_q) / (frame.timestamp - self.last_timestamp)
            self.last_q, self.last_timestamp = q.copy(), frame.timestamp
        if self.stop_request is not None:
            self._stop(now, self.stop_request)
            self.stop_request = None
        terminal = (State.DONE, State.HOLD_LOADED, State.RECOVERY_REQUIRED, State.STOPPED_HOME)
        if not valid and self.state not in terminal:
            self._stop(now, "invalid or stale sensor frame: " + frame.reason, recovery=True)
        if valid and new_measurement:
            self._advance(frame, now, q, dq)
        return self._output(now)

    def _advance(self, frame, now, q, dq):
        def evidence(kind):
            return frame.semantics.verdict(kind, now, self.scope, instance=kind not in ("source", "space"))
        source, space = evidence("source"), evidence("space")
        held, empty = evidence("held"), evidence("empty")
        release = evidence("release")
        if held == Verdict.CONFIRMED:
            self.payload_expected = True
        if release == Verdict.CONFIRMED and empty == Verdict.CONFIRMED:
            self.payload_expected = False
        elapsed = now - self.entered_at
        if self.state == State.WAIT_TARGET:
            self._next_cycle(now)
            return
        if self.state == State.STOPPING:
            if frame.execution_stopped is True:
                if self.force_recovery:
                    self._transition(State.RECOVERY_REQUIRED, now, self.reason)
                elif held == Verdict.CONFIRMED:
                    self._transition(State.HOLD_LOADED, now, "braked with verified payload; preserve posture")
                elif empty == Verdict.CONFIRMED and self.payload_expected:
                    self._transition(State.RECOVERY_REQUIRED, now, "previous payload missing without supported release; no home motion")
                elif empty == Verdict.CONFIRMED and self.park_when_empty:
                    self._bridge(State.GO_HOME, "neutral_return", now, frame, "braked and verified empty; park")
                else:
                    self._transition(State.RECOVERY_REQUIRED, now, "braked; custody uncertain or parking disabled")
            return
        if self.state == State.STOPPED_HOME and self.resume_request:
            if empty == Verdict.CONFIRMED:
                self.resume_request = False
                self.scope = Scope(self.scope.cycle + 1, 0, self.scope.object_id, self.scope.slot_id)
                self.reserved_until = -math.inf
                self._transition(State.WAIT_SOURCE, now, "explicit resume; reacquire prerequisites")
            return
        if self.state in (State.WAIT_SOURCE, State.WAIT_SPACE):
            if source != Verdict.CONFIRMED:
                if self.state != State.WAIT_SOURCE:
                    self._transition(State.WAIT_SOURCE, now, "source not confirmed")
            elif space != Verdict.CONFIRMED:
                if self.state != State.WAIT_SPACE:
                    self._transition(State.WAIT_SPACE, now, "destination not confirmed free")
            elif empty == Verdict.CONFIRMED and frame.execution_stopped is True:
                self.reserved_until = now + self.config.reservation_s
                self._bridge(State.ALIGN_PICK, "pick_entry", now, frame, "empty hands and workspace confirmed")
            return
        if self.state in (State.ALIGN_PICK, State.CARRY_TO_PLACE):
            skill = "pick" if self.state == State.ALIGN_PICK else "place"
            if skill == "place":
                self._custody_guard(held, now)
            else:
                self._empty_guard(empty, now)
            if self.state == State.STOPPING:
                return
            if space == Verdict.REJECTED or now > self.reserved_until:
                self._stop(now, "destination blocked or reservation expired")
                return
            if skill == "pick" and source == Verdict.REJECTED:
                self._stop(now, "source no longer available")
                return
            self.command = self.move.poll(now)
            ready = self.move.done(now) and self.progress.entry_ready(skill, q, dq)
            ready = ready and space == Verdict.CONFIRMED
            if skill == "pick":
                ready = ready and source == Verdict.CONFIRMED and empty == Verdict.CONFIRMED
            if self._sustained(ready, now, self.config.entry_dwell_s):
                self._activate(skill, now)
            elif elapsed >= self.config.entry_timeout_s:
                self._stop(now, f"{skill} entry did not settle before timeout")
            return
        if self.state in (State.PICK_ACT, State.PLACE_ACT):
            skill = "pick" if self.state == State.PICK_ACT else "place"
            if elapsed >= self.config.act_timeout_s:
                self._stop(now, f"{skill} ACT timed out", recovery=True)
                return
            if skill == "place":
                if space == Verdict.REJECTED and release != Verdict.CONFIRMED:
                    self._stop(now, "destination became blocked before release")
                    return
                # Valid release may precede the pose-terminal score; contact loss
                # alone never substitutes for supported placement.
                if release != Verdict.CONFIRMED:
                    self._custody_guard(held, now)
                    if self.state == State.STOPPING:
                        return
            try:
                target = self.policies.act(skill, q, frame.images)
                if target is None:  # Async worker has not returned this generation.
                    if now - self.last_act_result_at >= self.config.inference_timeout_s:
                        self._stop(now, f"{skill} inference deadline missed", recovery=True)
                    return
                target = np.asarray(target, dtype=float)
                if target.shape != (17,) or not np.isfinite(target).all() or np.any(target < self.limits[:, 0]) or np.any(target > self.limits[:, 1]):
                    raise ValueError("ACT target outside finite model limits")
                self.command = target.copy()
                self.last_act_result_at = now
                score = self.progress.score(skill, q, dq, elapsed)
                if self._sustained(math.isfinite(score) and score >= self.progress.threshold(skill), now, self.progress.dwell_s(skill)):
                    self._transition(State.VERIFY_GRASP if skill == "pick" else State.VERIFY_RELEASE,
                                     now, f"{skill} pose complete; await outcome evidence")
                elif elapsed >= self.config.act_timeout_s:
                    self._stop(now, f"{skill} ACT timed out", recovery=True)
            except Exception as exc:
                self._stop(now, f"{skill} inference failed: {type(exc).__name__}: {exc}", recovery=True)
            return
        if self.state == State.VERIFY_GRASP:
            if evidence("grasp") == Verdict.CONFIRMED and held == Verdict.CONFIRMED:
                if space == Verdict.REJECTED or now > self.reserved_until:
                    self._stop(now, "destination blocked or reservation expired before carry")
                    return
                self._bridge(State.CARRY_TO_PLACE, "place_entry", now, frame, "grasp and payload confirmed")
            elif elapsed >= self.config.confirmation_timeout_s:
                self._stop(now, "grasp not confirmed before timeout")
            return
        if self.state == State.VERIFY_RELEASE:
            if release == Verdict.CONFIRMED and empty == Verdict.CONFIRMED:
                self._bridge(State.RETURN_HOME, "neutral_return", now, frame, "supported release and empty hands confirmed")
            elif elapsed >= self.config.confirmation_timeout_s:
                self._stop(now, "release not confirmed before timeout", recovery=held != Verdict.CONFIRMED)
            return
        if self.state in (State.RETURN_HOME, State.GO_HOME):
            if empty != Verdict.CONFIRMED:
                self._stop(now, "empty-hand evidence lost during home motion", recovery=True)
                return
            self.command = self.move.poll(now)
            ready = self.move.done(now) and np.max(np.abs(q - self.move.target_q)) <= self.config.home_tolerance_rad and np.max(np.abs(dq)) < 0.12
            if self._sustained(ready, now, self.config.entry_dwell_s):
                if self.state == State.GO_HOME:
                    self._transition(State.STOPPED_HOME, now, "empty-hand park complete")
                else:
                    self.completed_cycles += 1
                    self._next_cycle(now)
            elif elapsed >= self.config.entry_timeout_s:
                self._stop(now, "home motion did not settle", recovery=True)

    def _output(self, now):
        moving = self.state in (State.ALIGN_PICK, State.PICK_ACT, State.VERIFY_GRASP,
                               State.CARRY_TO_PLACE, State.PLACE_ACT, State.VERIFY_RELEASE,
                               State.RETURN_HOME, State.GO_HOME)
        goal = JointGoal(now, now + self.config.goal_ttl_s, self.generation,
                         self.command.copy(), str(self.state), stop=not moving)
        return SupervisorOutput(now, str(self.state), goal, self.scope, self.reason,
                                self.completed_cycles, physical_execution_ready=False)
