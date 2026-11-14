"""Observable behavior of skill selection, custody, braking and repeat guards."""

import numpy as np
import pytest

from .contracts import Evidence, Scope, SemanticState, SensorFrame, Verdict
from .realtime import CommandExecutor
from .supervisor import State, SupervisedExecutor


class Policies:
    def __init__(self, pending=False):
        self.active = None
        self.calls = []
        self.pending = pending

    def activate(self, skill):
        self.active = skill
        self.calls.append(skill)

    def deactivate(self):
        self.active = None

    def act(self, skill, q, images):
        assert skill == self.active
        return None if self.pending else q.copy()


class Progress:
    def entry_ready(self, skill, q, dq):
        return np.max(np.abs(dq)) < 0.1

    def score(self, skill, q, dq, elapsed):
        return float(elapsed >= 0.3)

    def threshold(self, skill):
        return 0.5

    def dwell_s(self, skill):
        return 0.1


def make(cycles=1, next_targets=None, pending=False, config=None):
    vectors = {"pick_entry": np.array([0.2] + [0.] * 16),
               "place_entry": np.array([-0.2] + [0.] * 16),
               "neutral_return": np.zeros(17)}
    anchors = {"entry_terminal_envelopes": {k: {"command": {"median": v}} for k, v in vectors.items()},
               "waist_yaw_command_rad": {"pick": 0.2, "place": -0.2, "neutral": 0.0}}
    limits = np.tile([-2., 2.], (17, 1))
    supervisor = SupervisedExecutor(Policies(pending), Progress(), anchors, limits,
                                   cycles=cycles, next_targets=next_targets, config=config)
    return Rig(supervisor, CommandExecutor(limits, np.zeros(17)))


class Rig:
    def __init__(self, supervisor, executor):
        self.s, self.e, self.now = supervisor, executor, -0.05
        self.states = []

    def tick(self, overrides=None, scope=None, expired=False, stopped=None, valid=True):
        self.now = round(self.now + 0.05, 8)
        state = self.s.state
        loaded = state in (State.VERIFY_GRASP, State.CARRY_TO_PLACE, State.PLACE_ACT, State.HOLD_LOADED)
        values = dict(source=True, space=True, held=loaded, empty=not loaded,
                      grasp=loaded, release=state in (State.VERIFY_RELEASE, State.RETURN_HOME, State.DONE))
        values.update(overrides or {})
        stamp = self.now - 2 if expired else self.now
        evidence = {k: Evidence(k, Verdict.UNKNOWN if v is None else Verdict.CONFIRMED if v else Verdict.REJECTED,
                                stamp, stamp + 0.2, self.s.scope if scope is None else scope)
                    for k, v in values.items()}
        frame = SensorFrame(self.now, self.e.q, semantics=SemanticState(evidence), valid=valid,
                            command_q=self.e.q, execution_stopped=self.e.stopped if stopped is None else stopped)
        output = self.s.tick(frame, self.now)
        self.e.submit(output.goal, self.now)
        for j in range(1, 6):
            self.e.step(self.now + j * 0.01)
        self.states.append(self.s.state)
        return output

    def reach(self, state, **kwargs):
        for _ in range(2000):
            result = self.tick(**kwargs)
            if self.s.state == state:
                return result
        pytest.fail(f"Expected {state}; got {self.s.state}: {self.s.reason}")


def test_three_cycles_call_each_policy_once_and_clear_scope():
    rig = make(cycles=3, next_targets=lambda n: (f"box{n}", f"slot{n}"))
    result = rig.reach(State.DONE)
    assert result.completed_cycles == 3
    assert rig.s.policies.calls == ["pick", "place"] * 3
    assert rig.s.scope == Scope(2, 2, "box2", "slot2")
    assert result.physical_execution_ready is False


@pytest.mark.parametrize("overrides,state", [({"source": False}, State.WAIT_SOURCE),
                                             ({"space": False}, State.WAIT_SPACE),
                                             ({"source": None}, State.WAIT_SOURCE),
                                             ({"empty": None}, State.WAIT_SOURCE)])
def test_workspace_and_empty_hand_prerequisites(overrides, state):
    rig = make()
    for _ in range(20):
        rig.tick(overrides)
    assert rig.s.state == state
    assert rig.s.policies.calls == []


@pytest.mark.parametrize("scope,expired", [(Scope(99, 0, "box1", "slot1"), False),
                                            (Scope(0, 0, "other", "slot1"), False),
                                            (Scope(0, 0, "box1", "other"), False), (None, True)])
def test_stale_or_mismatched_evidence_cannot_start_pick(scope, expired):
    rig = make()
    for _ in range(20):
        rig.tick(scope=scope, expired=expired)
    assert rig.s.state == State.WAIT_SOURCE
    assert rig.s.policies.calls == []


def test_no_grasp_proof_never_starts_carry_or_place():
    rig = make()
    rig.reach(State.VERIFY_GRASP)
    rig.reach(State.STOPPED_HOME, overrides={"grasp": None, "held": False, "empty": True})
    assert State.CARRY_TO_PLACE not in rig.states
    assert rig.s.policies.calls == ["pick"]


@pytest.mark.parametrize("empty,held,terminal", [(True, False, State.STOPPED_HOME),
                                                (False, True, State.HOLD_LOADED),
                                                (None, None, State.RECOVERY_REQUIRED)])
def test_stop_brakes_before_routing_based_on_custody(empty, held, terminal):
    rig = make()
    rig.reach(State.ALIGN_PICK if terminal == State.STOPPED_HOME else State.CARRY_TO_PLACE)
    rig.s.request_stop()
    rig.tick({"empty": empty, "held": held}, stopped=False)
    assert rig.s.state == State.STOPPING
    rig.reach(terminal, overrides={"empty": empty, "held": held})
    if terminal != State.STOPPED_HOME:
        assert State.GO_HOME not in rig.states


def test_dropped_object_never_counts_as_placement_or_auto_home():
    rig = make()
    rig.reach(State.CARRY_TO_PLACE)
    rig.reach(State.RECOVERY_REQUIRED, overrides={"held": False, "empty": True})
    assert rig.s.completed_cycles == 0
    assert State.GO_HOME not in rig.states
    assert State.RETURN_HOME not in rig.states
    assert rig.s.policies.calls == ["pick"]


def test_simultaneous_operator_stop_and_drop_cannot_bypass_custody_history():
    rig = make()
    rig.reach(State.CARRY_TO_PLACE)
    rig.s.request_stop()
    rig.tick({"held": False, "empty": True, "release": False}, stopped=False)
    rig.reach(State.RECOVERY_REQUIRED, overrides={"held": False, "empty": True, "release": False})
    assert State.GO_HOME not in rig.states
    assert State.RETURN_HOME not in rig.states
    assert rig.s.policies.calls == ["pick"]


def test_contact_loss_without_supported_release_stops_place():
    rig = make()
    rig.reach(State.PLACE_ACT)
    rig.reach(State.RECOVERY_REQUIRED, overrides={"held": False, "empty": True, "release": False})
    assert State.RETURN_HOME not in rig.states
    assert rig.s.completed_cycles == 0


def test_missing_inference_is_bounded_independent_of_task_timeout():
    rig = make(pending=True)
    rig.reach(State.PICK_ACT)
    started = rig.now
    rig.reach(State.RECOVERY_REQUIRED)
    assert rig.now - started < 1
    assert "inference deadline" in rig.s.reason


def test_invalid_sensor_during_motion_stops_and_requires_recovery():
    rig = make()
    rig.reach(State.ALIGN_PICK)
    rig.tick(valid=False)
    assert rig.s.state == State.STOPPING
    rig.reach(State.RECOVERY_REQUIRED)
    assert rig.s.policies.calls == []


def test_unlimited_cycles_wait_for_assignment_instead_of_reusing_slot():
    rig = make(cycles=None)
    rig.reach(State.WAIT_TARGET)
    assert rig.s.completed_cycles == 1
    assert rig.s.policies.calls == ["pick", "place"]


def test_target_wait_accepts_explicit_new_assignment():
    rig = make(cycles=None)
    rig.reach(State.WAIT_TARGET)
    previous = rig.s.scope
    rig.s.assign_targets("new_box", "new_slot")
    rig.tick(scope=previous)
    assert rig.s.state == State.WAIT_SOURCE
    assert rig.s.scope == Scope(1, 0, "new_box", "new_slot")
    rig.tick(scope=previous)
    assert rig.s.state == State.WAIT_SOURCE


def test_target_provider_can_supply_assignment_after_waiting():
    targets = []
    rig = make(cycles=None, next_targets=lambda n: targets[0] if targets else None)
    rig.reach(State.WAIT_TARGET)
    targets.append(("next", "free"))
    rig.tick()
    assert rig.s.state == State.WAIT_SOURCE
    assert rig.s.scope == Scope(1, 0, "next", "free")


def test_newly_blocked_destination_prevents_carry():
    rig = make()
    rig.reach(State.VERIFY_GRASP)
    rig.tick({"space": False})
    assert rig.s.state == State.STOPPING
    rig.reach(State.HOLD_LOADED, overrides={"held": True, "empty": False, "space": False})
    assert State.CARRY_TO_PLACE not in rig.states


@pytest.mark.parametrize("empty", [False, None])
def test_loss_of_empty_hand_proof_during_alignment_prevents_pick(empty):
    rig = make()
    rig.reach(State.ALIGN_PICK)
    for _ in range(100):
        rig.tick({"empty": empty, "held": None})
    assert rig.s.state == State.RECOVERY_REQUIRED
    assert rig.s.policies.calls == []


def test_occluded_destination_cannot_unlock_pick_from_old_reservation():
    rig = make()
    rig.reach(State.ALIGN_PICK)
    for _ in range(100):
        rig.tick({"space": None})
    assert rig.s.state == State.ALIGN_PICK
    assert rig.s.policies.calls == []


def test_stop_is_latched_until_explicit_resume_and_fresh_cycle_evidence():
    rig = make()
    rig.reach(State.ALIGN_PICK)
    rig.s.request_stop()
    rig.reach(State.STOPPED_HOME)
    old_scope = rig.s.scope
    for _ in range(10):
        rig.tick()
    assert rig.s.state == State.STOPPED_HOME
    rig.s.resume()
    rig.tick()
    for _ in range(10):
        rig.tick(scope=old_scope)
    assert rig.s.state == State.WAIT_SOURCE
    assert rig.s.scope.cycle == old_scope.cycle + 1


@pytest.mark.parametrize("cycles", [0, -1, True, 1.5])
def test_invalid_cycle_count_rejected(cycles):
    with pytest.raises(ValueError):
        make(cycles=cycles)


def test_clock_reversal_is_not_accepted():
    rig = make()
    rig.tick()
    with pytest.raises(ValueError):
        rig.s.tick(SensorFrame(-1, np.zeros(17)), now=-1)


def test_duplicate_sensor_measurements_do_not_advance_entry_dwell():
    rig = make()
    rig.reach(State.ALIGN_PICK)
    first = rig.now
    for j in range(1, 4):
        rig.s.tick(SensorFrame(first, rig.e.q, command_q=rig.e.q), now=first + j * 0.05)
    assert rig.s.policies.calls == []
