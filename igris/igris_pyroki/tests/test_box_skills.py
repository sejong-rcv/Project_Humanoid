"""Geometry and lifecycle regressions; no DDS, MuJoCo or physical actuation."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from igris_pyroki._rigid import compose_pose, quaternion_angle, relative_pose
from igris_pyroki.box_skills import BoxSkillPhase, BoxSkillSession, VirtualBoxGrasp
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose, UpperBodyPoses


class CartesianIK:
    """Exactly controllable two-hand FK, with explicit failure injection."""

    config = SimpleNamespace(max_position_error_m=0.008, max_orientation_error_rad=0.08)
    sdk_limits = (np.full(31, -10.0), np.full(31, 10.0))

    def __init__(self):
        self.fail = False
        self.collide = False
        self.change_leg = False

    def reset(self, seed):
        pass

    def forward(self, q):
        return HandPoses(Pose(q.q_sdk[15:18], q.q_sdk[18:22]),
                         Pose(q.q_sdk[22:25], q.q_sdk[25:29]))

    def forward_upper_body(self, q):
        # Nonzero pivot exposes rotations incorrectly applied about base origin.
        yaw = q.q_sdk[0]
        torso = Pose([0.1, 0.02, 0.4], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        hands = self.forward(q)
        return UpperBodyPoses(torso, hands.left, hands.right)

    def solve(self, seed, left, right):
        q = seed.q_sdk.copy()
        q[15:18], q[18:22] = left.position, left.wxyz
        q[22:25], q[25:29] = right.position, right.wxyz
        if self.change_leg:
            q[3] += 0.1
        return SimpleNamespace(success=not self.fail, reasons=("position_residual",) if self.fail else (),
                               configuration=RobotConfiguration(q))

    def check_self_collision_path(self, start, end, **kwargs):
        return SimpleNamespace(collision_free=not self.collide,
                               min_collision_distance_m=-0.01 if self.collide else 0.05)


@pytest.fixture
def setup():
    q = np.zeros(31)
    q[1:15] = np.linspace(-0.1, 0.1, 14)
    q[15:18], q[18] = [0.4, 0.2, 0.4], 1
    q[22:25], q[25] = [0.4, -0.2, 0.4], 1
    configuration = RobotConfiguration(q)
    ik = CartesianIK()
    return ik, configuration, BoxSkillSession(ik, return_configuration=configuration)


def lock(setup):
    ik, q, session = setup
    session.capture_grasp(q, operator_confirmed=True)
    return ik, q, session


def test_capture_is_zero_jump_and_uses_palm_centers(setup):
    ik, q, session = setup
    with pytest.raises(ValueError, match="confirmation"):
        session.capture_grasp(q, operator_confirmed=False)
    grasp = session.capture_grasp(q, operator_confirmed=True)
    np.testing.assert_allclose(grasp.object_pose.position, [0.4, 0, 0.525])
    targets = grasp.targets(grasp.object_pose)
    for a, b in ((targets.left, ik.forward(q).left), (targets.right, ik.forward(q).right)):
        np.testing.assert_allclose(a.position, b.position, atol=1e-12)
        assert quaternion_angle(a.wxyz, b.wxyz) < 1e-7


def test_retract_rotates_one_rigid_object_and_keeps_lower_body(setup):
    ik, q, session = lock(setup)
    grasp = session.grasp
    plan = session.plan_retract(inward_m=0.02, tilt_rad=math.radians(10), lift_m=0.01)
    assert plan.success, plan.reasons
    assert session.phase is BoxSkillPhase.GRASP_LOCKED
    np.testing.assert_allclose(plan.object_poses[-1].position, [0.38, 0, 0.535])
    assert plan.owned_q.shape[1] == 14
    for configuration, pose in zip(plan.configurations, plan.object_poses):
        np.testing.assert_array_equal(configuration.q_sdk[:15], q.q_sdk[:15])
        actual = ik.forward(configuration)
        expected = grasp.targets(pose)
        np.testing.assert_allclose(actual.left.position, expected.left.position, atol=1e-12)
        np.testing.assert_allclose(actual.right.position, expected.right.position, atol=1e-12)
    session.complete(plan, plan.configuration)
    assert session.phase is BoxSkillPhase.RETRACTED


def test_candidate_retry_rejects_colliding_transition_without_teleporting(setup):
    ik, start, session = lock(setup)
    checked = []
    def candidates(seed, left, right):
        result = ik.solve(seed, left, right)
        yield result
        yield result
    def path(a, b, **kwargs):
        checked.append(a.q_sdk.copy())
        return SimpleNamespace(collision_free=len(checked) > 1,
                               min_collision_distance_m=-.01 if len(checked) == 1 else .05)
    ik.solve_candidates = candidates
    ik.check_self_collision_path = path
    plan = session.plan_retract(inward_m=.001, tilt_rad=0.)
    assert plan.success, plan.reasons
    assert len(checked) == 2
    np.testing.assert_array_equal(checked[0], start.q_sdk)
    np.testing.assert_array_equal(checked[1], start.q_sdk)
    assert plan.min_self_clearance_m == .05


def test_all_failed_candidates_leave_only_checked_prefix(setup):
    ik, start, session = lock(setup)
    def candidates(seed, left, right):
        yield ik.solve(seed, left, right)
        yield ik.solve(seed, left, right)
    ik.solve_candidates = candidates
    ik.collide = True
    plan = session.plan_retract(inward_m=.001, tilt_rad=0.)
    assert not plan.success
    assert plan.reasons == ("self_collision_path",)
    assert len(plan.configurations) == 1
    np.testing.assert_array_equal(plan.configuration.q_sdk, start.q_sdk)


@pytest.mark.parametrize("failure", ["fixed_joint_changed", "joint_limit", "grasp_closure_path"])
def test_reseeded_candidates_cannot_bypass_other_path_gates(setup, failure):
    ik, start, session = lock(setup)
    def candidates(seed, left, right):
        good = ik.solve(seed, left, right)
        bad = good.configuration.q_sdk.copy()
        if failure == "fixed_joint_changed":
            bad[3] += .1
        elif failure == "joint_limit":
            bad[15] = 11.
        else:
            bad[15] += .02
        yield SimpleNamespace(success=True, configuration=RobotConfiguration(bad), reasons=())
        yield good
    ik.solve_candidates = candidates
    plan = session.plan_retract(inward_m=.001, tilt_rad=0.)
    assert plan.success, plan.reasons
    assert plan.candidate_attempts[0]["reasons"] == [failure]
    assert plan.candidate_attempts[1]["success"]
    assert len(plan.configurations) == 2
    np.testing.assert_array_equal(plan.configuration.q_sdk[:15], start.q_sdk[:15])


def test_lift_finishes_before_retract_and_tilt_start(setup):
    ik, q, session = lock(setup)
    plan = session.plan_lift_retract(lift_m=.03, inward_m=.04, tilt_rad=math.radians(20))
    assert plan.success, plan.reasons
    positions = np.array([p.position for p in plan.object_poses])
    lift_end = next(i for i, p in enumerate(positions) if np.allclose(p, [.4, 0, .555]))
    np.testing.assert_allclose(positions[:lift_end+1, 0], .4)
    for pose in plan.object_poses[:lift_end+1]:
        assert quaternion_angle(pose.wxyz, [1, 0, 0, 0]) < 1e-7
    np.testing.assert_allclose(positions[lift_end:, 2], .555)
    np.testing.assert_allclose(positions[-1], [.36, 0, .555])
    assert session.phase is BoxSkillPhase.GRASP_LOCKED


def test_payload_guard_checks_initial_pose_and_between_waypoints(setup):
    ik, q, _ = setup
    # Endpoints are clear; the in-between pose crosses the artificial obstacle.
    def clearance(q, pose):
        return -.01 if .535 < pose.position[2] < .545 else .05
    session = BoxSkillSession(ik, return_configuration=q, position_step_m=.1,
                              payload_clearance=clearance)
    session.capture_grasp(q, operator_confirmed=True)
    plan = session.plan_lift_retract(lift_m=.04, inward_m=0, tilt_rad=0)
    assert not plan.success
    assert plan.reasons == ("payload_collision_path",)
    assert len(plan.configurations) == 1
    assert plan.min_payload_clearance_m < 0
    blocked = BoxSkillSession(ik, return_configuration=q,
                             payload_clearance=lambda q, p: float("nan"))
    blocked.capture_grasp(q, operator_confirmed=True)
    plan = blocked.plan_lift_retract(lift_m=.01, inward_m=0, tilt_rad=0)
    assert not plan.success
    assert plan.reasons == ("payload_clearance_invalid",)


def test_yaw_follows_torso_pivot_not_pelvis_origin(setup):
    ik, q, session = lock(setup)
    offset = relative_pose(ik.forward_upper_body(q).torso, session.object_pose)
    plan = session.plan_turn(waist_yaw_rad=0.2)
    assert plan.success, plan.reasons
    assert plan.owned_joint_ids == (0, *range(15, 29))
    assert plan.configuration.q_sdk[0] == pytest.approx(0.2)
    np.testing.assert_array_equal(plan.configuration.q_sdk[1:15], q.q_sdk[1:15])
    expected = compose_pose(ik.forward_upper_body(plan.configuration).torso, offset)
    np.testing.assert_allclose(plan.object_poses[-1].position, expected.position)


def test_place_release_return_repeat_and_explicit_completion(setup):
    ik, q, session = lock(setup)
    with pytest.raises(ValueError, match="release_required"):
        session.plan_return()
    turn = session.plan_turn(waist_yaw_rad=0.1)
    session.complete(turn, turn.configuration)
    target = session.object_pose.translated([0.01, 0, 0])
    via = session.object_pose.translated([0, 0, 0.01])
    plan = session.plan_place(target, via=via)
    assert plan.success, plan.reasons
    assert any(np.allclose(p.position, via.position) for p in plan.object_poses)
    session.complete(plan, plan.configuration)
    assert session.phase is BoxSkillPhase.PLACED
    with pytest.raises(ValueError, match="support_confirmation"):
        session.plan_release(separation_per_hand_m=0.02, support_confirmed=False)
    release = session.plan_release(separation_per_hand_m=0.02, support_confirmed=True)
    assert release.success
    before = ik.forward(session.configuration)
    after = ik.forward(release.configuration)
    assert np.linalg.norm(after.left.position - after.right.position) == pytest.approx(
        np.linalg.norm(before.left.position - before.right.position) + 0.04)
    assert session.grasp is not None  # planning does not release the lock
    session.complete(release, release.configuration)
    assert session.grasp is None
    returned = session.plan_return()
    assert returned.success
    session.complete(returned, returned.configuration)
    np.testing.assert_allclose(session.configuration.q_sdk, q.q_sdk)
    assert session.phase is BoxSkillPhase.RETURNED
    session.capture_grasp(q, operator_confirmed=True)
    assert session.phase is BoxSkillPhase.GRASP_LOCKED


@pytest.mark.parametrize("fault,reason", [("fail", "position_residual"),
                                         ("collide", "self_collision_path"),
                                         ("change_leg", "fixed_joint_changed")])
def test_failed_plan_never_advances_or_accepts_best_effort(setup, fault, reason):
    ik, q, session = lock(setup)
    setattr(ik, fault, True)
    plan = session.plan_retract(inward_m=0.01, tilt_rad=0)
    assert not plan.success and reason in plan.reasons
    np.testing.assert_array_equal(session.configuration.q_sdk, q.q_sdk)
    with pytest.raises(ValueError, match="blocked_plan"):
        session.complete(plan, plan.configuration)
    assert session.phase is BoxSkillPhase.GRASP_LOCKED


def test_stale_cancel_foreign_and_unreached_feedback_are_rejected(setup):
    ik, q, session = lock(setup)
    first = session.plan_retract(inward_m=0.05, tilt_rad=0)
    second = session.plan_retract(inward_m=0.05, tilt_rad=0)
    with pytest.raises(ValueError, match="stale"):
        session.complete(first, first.configuration)
    with pytest.raises(ValueError, match="endpoint_not_reached"):
        session.complete(second, q)
    session.cancel()
    assert session.grasp is not None
    with pytest.raises(ValueError, match="stale"):
        session.complete(second, second.configuration)
    cancelled = session.plan_turn(waist_yaw_rad=0.1, cancelled=lambda: True)
    assert not cancelled.success and cancelled.reasons == ("cancelled",)
    session.hand_back(q, operator_confirmed=True)
    assert session.phase is BoxSkillPhase.HAND_CONTROL


def test_joint_limits_and_grasp_closure_are_hard_failures(setup):
    ik, q, session = lock(setup)
    assert "joint_limit" in session.plan_turn(waist_yaw_rad=11).reasons
    original = ik.solve
    def shifted(seed, left, right):
        return original(seed, left.translated([0.009, 0, 0]), right)
    ik.solve = shifted
    plan = session.plan_retract(inward_m=0.01, tilt_rad=0)
    assert not plan.success and plan.reasons == ("grasp_closure_path",)
