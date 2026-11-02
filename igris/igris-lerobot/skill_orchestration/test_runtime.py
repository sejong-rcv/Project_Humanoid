"""Offline behavior checks for skill sequencing and bounded joint commands."""

import numpy as np
import pytest

from .act import PolicyBank
from .motion import CommandLimiter, JointMove
from .runtime import Observation, Phase, SkillExecutor


DT = 0.05


class FakePolicies:
    def __init__(self):
        self.active = None
        self.activations = []
        self.calls = []

    def activate(self, skill):
        self.active = skill
        self.activations.append(skill)

    def deactivate(self):
        self.active = None

    def act(self, skill, q, images):
        assert self.active == skill
        self.calls.append(skill)
        target = q.copy()
        target[3:] = 0.15 if skill == "pick" else 0.0
        return target


class FakeProgress:
    def __init__(self):
        self.allow_entry = True
        self.ready_score = 1.0

    def entry_ready(self, skill, q, dq):
        return self.allow_entry

    def score(self, skill, q, dq, elapsed):
        return self.ready_score

    def threshold(self, skill):
        return 0.8

    def dwell_s(self, skill):
        return 0.15


def anchors():
    zero = np.zeros(17)
    pick = zero.copy()
    pick[0] = 0.2
    place = zero.copy()
    place[0] = -0.2
    place[3:] = 0.15
    return {
        "entry_terminal_envelopes": {
            "pick_entry": {"command": {"median": pick.tolist()}},
            "place_entry": {"command": {"median": place.tolist()}},
            "neutral_return": {
                "command": {"median": zero.tolist()},
                "observation": {"median": zero.tolist(), "p01": (-0.05 + zero).tolist(),
                                "p99": (0.05 + zero).tolist()},
            },
        },
        "carry_arm_command_rad": [0.15] * 14,
        "waist_yaw_command_rad": {"pick": 0.2, "place": -0.2, "neutral": 0.0},
        "bridges": {name: {"duration_s_median": 0.2} for name in ("initial", "transfer", "return")},
    }


def make_executor(**kwargs):
    policies, progress = FakePolicies(), FakeProgress()
    executor = SkillExecutor(policies, progress, anchors(), np.tile([-2.0, 2.0], (17, 1)), **kwargs)
    return executor


def tick(executor, now, confirmed=True):
    q = np.zeros(17) if executor.limiter.q is None else executor.limiter.q.copy()
    return executor.tick(Observation(now, q, grasp_confirmed=confirmed, release_confirmed=confirmed))


def reach_phase(executor, phase, now=0.0, confirmed=True):
    for _ in range(1000):
        command = tick(executor, now, confirmed)
        if executor.phase == phase:
            return now, command
        assert executor.phase != Phase.HOLD, executor.reason
        now += DT
    pytest.fail(f"Did not reach {phase}; final phase {executor.phase}")


def test_two_complete_cycles_follow_skill_order_and_reactivate_each_act():
    executor = make_executor(cycles=2)
    now, command = reach_phase(executor, Phase.DONE)
    assert executor.completed_cycles == 2
    assert [event["to"] for event in executor.events] == [
        Phase.ALIGN_PICK, Phase.PICK, Phase.CARRY, Phase.PLACE, Phase.RETURN,
        Phase.ALIGN_PICK, Phase.PICK, Phase.CARRY, Phase.PLACE, Phase.RETURN, Phase.DONE,
    ]
    assert executor.policies.activations == ["pick", "place", "pick", "place"]
    assert set(executor.policies.calls) == {"pick", "place"}
    assert command.physical_execution_ready is False
    assert executor.policies.active is None
    previous = command.joints.copy()
    np.testing.assert_array_equal(tick(executor, now + DT).joints, previous)


def test_bank_resets_policy_and_both_processors_at_every_activation():
    class Resettable:
        def __init__(self):
            self.count = 0
        def reset(self):
            self.count += 1
    bank = PolicyBank.__new__(PolicyBank)
    bank.policies = {skill: Resettable() for skill in ("pick", "place")}
    bank.pre = {skill: Resettable() for skill in ("pick", "place")}
    bank.post = {skill: Resettable() for skill in ("pick", "place")}
    bank.resets = {"pick": 0, "place": 0}
    bank.active = None
    for skill in ("pick", "place", "pick"):
        bank.activate(skill)
    assert bank.active == "pick"
    assert bank.resets == {"pick": 2, "place": 1}
    for group in (bank.policies, bank.pre, bank.post):
        assert group["pick"].count == 2
        assert group["place"].count == 1


def test_finished_alignment_waits_for_observed_entry_pose_and_dwell():
    executor = make_executor()
    executor.progress.allow_entry = False
    tick(executor, 0.0)
    now = 0.0
    for _ in range(80):
        now += DT
        tick(executor, now)
    assert executor.move.done(now)
    assert executor.phase == Phase.ALIGN_PICK
    assert executor.policies.activations == []
    executor.progress.allow_entry = True
    for _ in range(4):
        now += DT
        tick(executor, now)
        assert executor.phase == Phase.ALIGN_PICK
    tick(executor, now + DT)
    assert executor.phase == Phase.PICK


@pytest.mark.parametrize("require_contact,confirmed,can_transfer", [
    (True, None, False), (True, False, False), (True, True, True),
    (False, None, True), (False, False, False), (False, True, True),
])
def test_contact_gate_distinguishes_missing_false_and_confirmed(require_contact, confirmed, can_transfer):
    executor = make_executor(require_contact=require_contact)
    now, _ = reach_phase(executor, Phase.PICK, confirmed=confirmed)
    for _ in range(7):
        now += DT
        tick(executor, now, confirmed)
    assert (executor.phase == Phase.CARRY) is can_transfer
    if not can_transfer:
        assert executor.phase == Phase.PICK
        assert "awaiting pick object/contact evidence" in executor.reason


def test_default_contact_policy_blocks_missing_release_evidence():
    executor = make_executor()
    now, _ = reach_phase(executor, Phase.PLACE)
    for _ in range(8):
        now += DT
        q = executor.limiter.q.copy()
        executor.tick(Observation(now, q, grasp_confirmed=True, release_confirmed=None))
    assert executor.phase == Phase.PLACE
    assert "awaiting place object/contact evidence" in executor.reason


def test_skill_timeout_enters_hold_and_requires_explicit_new_session():
    executor = make_executor(skill_timeout=0.3)
    executor.progress.allow_entry = False
    now, command = reach_phase(executor, Phase.HOLD)
    assert "timed out" in command.reason
    assert executor.policies.active is None
    executor.progress.allow_entry = True
    resumed = tick(executor, now + DT)
    assert resumed.phase == Phase.HOLD
    np.testing.assert_array_equal(resumed.joints, command.joints)
    with pytest.raises(RuntimeError, match="already started"):
        executor.start(Observation(now + 2 * DT, command.joints))


@pytest.mark.parametrize("timestamp,wall_now", [
    (0.0, 0.0), (-0.1, -0.1), (0.3, 0.3), (0.1, 0.5), (0.1, 0.0),
])
def test_stale_or_out_of_order_observations_hold_without_auto_resume(timestamp, wall_now):
    executor = make_executor()
    tick(executor, 0.0)
    command = executor.tick(Observation(timestamp, np.zeros(17)), now=wall_now)
    assert command.phase == Phase.HOLD
    assert "stale or nonmonotonic" in command.reason
    assert executor.policies.active is None
    assert tick(executor, 0.15).phase == Phase.HOLD


@pytest.mark.parametrize("timestamp,wall_now", [(0.0, 10.0), (10.0, 0.0)])
def test_first_observation_must_be_fresh_before_any_motion_starts(timestamp, wall_now):
    executor = make_executor()
    command = executor.tick(Observation(timestamp, np.zeros(17)), now=wall_now)
    assert command.phase == Phase.HOLD
    assert executor.policies.activations == []
    np.testing.assert_array_equal(command.joints, np.zeros(17))
    assert executor.policies.active is None


def test_contact_denial_resets_completion_dwell():
    executor = make_executor(require_contact=False)
    now, _ = reach_phase(executor, Phase.PICK)
    tick(executor, now + DT, None)
    tick(executor, now + 2 * DT, None)
    tick(executor, now + 3 * DT, False)
    tick(executor, now + 4 * DT, None)
    tick(executor, now + 5 * DT, None)
    assert executor.phase == Phase.PICK
    tick(executor, now + 6 * DT, None)
    assert executor.phase == Phase.PICK
    tick(executor, now + 7 * DT, None)
    assert executor.phase == Phase.CARRY


def test_nonfinite_observation_holds_without_publishing_nonfinite_command():
    executor = make_executor()
    tick(executor, 0.0)
    q = np.zeros(17)
    q[4] = np.nan
    command = executor.tick(Observation(DT, q))
    assert command.phase == Phase.HOLD
    assert np.isfinite(command.joints).all()


def test_cancel_deactivates_and_never_auto_resumes():
    executor = make_executor()
    now, _ = reach_phase(executor, Phase.PICK)
    command = executor.cancel(now)
    assert command.phase == Phase.HOLD
    assert executor.policies.active is None
    assert tick(executor, now + DT).phase == Phase.HOLD


@pytest.mark.parametrize("displacement", [0.001, 0.2, 2.5, 20.0])
def test_quintic_motion_respects_analytic_velocity_and_acceleration_limits(displacement):
    start = np.linspace(-0.2, 0.2, 17)
    target = start + np.linspace(-displacement, displacement, 17)
    velocity_limit, acceleration_limit = 0.6, 1.1
    move = JointMove.start(start, target, 10.0, minimum_duration=0.3,
                           max_velocity=velocity_limit, max_acceleration=acceleration_limit)
    assert move.duration >= 0.3
    np.testing.assert_allclose(move.poll(9.0), start)
    np.testing.assert_allclose(move.poll(10.0), start)
    np.testing.assert_allclose(move.poll(10.0 + move.duration), target, atol=1e-12)
    assert not move.done(10.0)
    assert move.done(10.0 + move.duration + 1e-9)
    times = np.linspace(10.0, 10.0 + move.duration, 5001)
    trajectory = np.stack([move.poll(t) for t in times])
    step = times[1] - times[0]
    observed_velocity = np.diff(trajectory, axis=0) / step
    observed_acceleration = np.diff(observed_velocity, axis=0) / step
    assert np.abs(observed_velocity).max() <= velocity_limit + 1e-7
    assert np.abs(observed_acceleration).max() <= acceleration_limit + 1e-6
    assert 1.875 * np.abs(target - start).max() / move.duration <= velocity_limit + 1e-12
    assert (10 / np.sqrt(3)) * np.abs(target - start).max() / move.duration**2 <= acceleration_limit + 1e-12


def test_cancelled_joint_skill_cannot_produce_more_samples():
    move = JointMove.start(np.zeros(17), np.ones(17), 0.0)
    move.cancel()
    with pytest.raises(RuntimeError, match="Cancelled"):
        move.poll(1.0)


@pytest.mark.parametrize("mode", ["constant_into_limit", "alternating_near_limit", "random_targets"])
def test_limiter_preserves_velocity_acceleration_and_mechanical_limits(mode):
    limits = np.tile([-0.2, 0.2], (17, 1))
    limiter = CommandLimiter(limits, max_velocity=1.0, max_acceleration=2.0)
    limiter.reset(np.zeros(17) + 0.18)
    positions = [limiter.q.copy()]
    rng = np.random.default_rng(731)
    for index in range(300):
        if mode == "constant_into_limit":
            target = np.full(17, 10.0)
        elif mode == "alternating_near_limit":
            target = np.full(17, 10.0 if (index // 12) % 2 == 0 else -10.0)
        else:
            target = rng.uniform(-5.0, 5.0, 17)
        positions.append(limiter.step(target, DT))
    positions = np.asarray(positions)
    velocity = np.diff(positions, axis=0) / DT
    acceleration = np.diff(np.vstack([np.zeros(17), velocity]), axis=0) / DT
    assert np.all(positions >= limits[:, 0] - 1e-12)
    assert np.all(positions <= limits[:, 1] + 1e-12)
    assert np.abs(velocity).max() <= 1.0 + 1e-10
    assert np.abs(acceleration).max() <= 2.0 + 1e-9, (
        mode, float(np.abs(acceleration).max()), np.unravel_index(np.argmax(np.abs(acceleration)), acceleration.shape))


def test_limiter_refuses_invalid_target_and_initial_position():
    limiter = CommandLimiter(np.tile([-1.0, 1.0], (17, 1)))
    with pytest.raises(ValueError, match="outside"):
        limiter.reset(np.full(17, 2.0))
    limiter.reset(np.zeros(17))
    for dt in [0.0, -0.1, 0.3, np.nan]:
        with pytest.raises(ValueError):
            limiter.step(np.zeros(17), dt)
    with pytest.raises(ValueError):
        limiter.step(np.full(17, np.nan), DT)
