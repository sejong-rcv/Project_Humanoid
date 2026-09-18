"""Algorithm-only moveJ/moveL contracts, using a Cartesian arm fixture."""
import numpy as np
import pytest

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import ARM_SDK_INDICES, FIXED_SDK_INDICES
from igris_ik.geometry import HandPoses, Pose
from igris_ik.result import IKResult, HandIKDiagnostics
from igris_ik.robot import BimanualTrajectoryPlanner, PlanFailure, TrajectoryLimits
from igris_ik.workspace import WorkspaceResult


class CartesianArms:
    sdk_limits = (np.full(31, -2.), np.full(31, 2.))

    def prime(self, q):
        pass

    def forward(self, q):
        q = q.q_sdk if isinstance(q, RobotConfiguration) else q
        return HandPoses(Pose(q[15:18] + [.4, .2, .3], [1, 0, 0, 0]),
                         Pose(q[22:25] + [.4, -.2, .3], [1, 0, 0, 0]))

    def solve(self, seed, left, right):
        q = seed.q_sdk.copy()
        q[15:18] = left.position - [.4, .2, .3]
        q[22:25] = right.position - [.4, -.2, .3]
        return IKResult(RobotConfiguration.from_sdk(q), True, True, (),
                        HandIKDiagnostics(0., 0., 0., 0., 0., False))

    def constraint_reasons(self, q):
        return ()


class Workspace:
    def check(self, left, right):
        return WorkspaceResult(True, (), .3, .3)


def test_movej_partial_joint_goal_is_quintic_bounded_and_keeps_balance_axes():
    planner = BimanualTrajectoryPlanner(CartesianArms(), Workspace())
    q = np.zeros(31); q[:3] = [.2, .1, -.1]
    capture = RobotConfiguration.from_sdk(q)
    plan = planner.plan_move_j(capture, {'l_shoulder_pitch': .2}, duration_s=.2)
    assert plan.duration_s >= .2
    np.testing.assert_array_equal(plan.full_q[0], q)
    assert plan.full_q[-1, 15] == pytest.approx(.2)
    np.testing.assert_array_equal(plan.full_q[:, FIXED_SDK_INDICES],
                                 np.tile(q[FIXED_SDK_INDICES], (len(plan.full_q), 1)))
    assert plan.max_joint_velocity_rad_s <= .1 + 1e-8
    assert plan.max_joint_acceleration_rad_s2 <= .5 + 1e-8
    assert plan.duration_s == pytest.approx((len(plan.full_q)-1)/plan.rate_hz)
    for goal in ({'waist_yaw': .1}, {'l_shoulder_pitch': np.nan}, {'unknown': 0.}, {}):
        with pytest.raises(ValueError):
            planner.plan_move_j(capture, goal, duration_s=1.)


def test_movel_is_one_way_from_capture_and_preserves_other_hand():
    ik = CartesianArms()
    planner = BimanualTrajectoryPlanner(ik, Workspace())
    capture = RobotConfiguration.from_sdk(np.zeros(31))
    hands = ik.forward(capture)
    goal = hands.left.translated([.05, .02, 0.])
    plan = planner.plan_move_l(capture, left=goal, duration_s=.5, rate_hz=40.)
    np.testing.assert_array_equal(plan.command.full_q[0], capture.q_sdk)
    np.testing.assert_allclose(plan.pose_trajectory.samples[-1].left.position, goal.position)
    for frame, target in zip(plan.command.full_q, plan.pose_trajectory.samples):
        actual = ik.forward(frame)
        np.testing.assert_allclose(actual.right.position, hands.right.position)
        assert np.linalg.norm(actual.left.position-target.left.position) <= .005
        delta = target.left.position-hands.left.position
        assert np.linalg.norm(np.cross(delta, [.05, .02, 0.])) < 1e-12
    assert plan.command.max_joint_velocity_rad_s <= .1+1e-8
    assert plan.command.max_joint_acceleration_rad_s2 <= .5+1e-8


def test_movej_rejects_collision_between_safe_endpoints():
    class Obstacle(CartesianArms):
        def constraint_reasons(self, q):
            return ('self_collision',) if .009 < q[15] < .011 else ()

    planner = BimanualTrajectoryPlanner(Obstacle(), Workspace())
    with pytest.raises(PlanFailure, match='self_collision'):
        planner.plan_move_j(RobotConfiguration.from_sdk(np.zeros(31)),
                            {'l_shoulder_pitch': .02}, duration_s=1., rate_hz=1.)


def test_profile_rounding_keeps_timestamps_and_executor_rate_consistent():
    from igris_ik.robot.trajectory import generate_profile, ProfileSpec
    ik = CartesianArms()
    poses = generate_profile(ik.forward(np.zeros(31)), ProfileSpec.symmetric_translation(
        axis='x', amplitude_m=.01, duration_s=.123, cycles=1), rate_hz=50.)
    assert poses.samples[-1].time_s == pytest.approx((len(poses.samples)-1)/poses.rate_hz)


def test_movel_checks_cartesian_deviation_between_joint_knots():
    class CurvedArm(CartesianArms):
        def forward(self, q):
            joints = q.q_sdk if isinstance(q, RobotConfiguration) else q
            hands = super().forward(q)
            return HandPoses(hands.left.translated(
                [0., .01*np.sin(4*np.pi*joints[15]/.05), 0.]), hands.right)

    ik = CurvedArm()
    capture = RobotConfiguration.from_sdk(np.zeros(31))
    with pytest.raises(PlanFailure, match='position_residual'):
        BimanualTrajectoryPlanner(ik, Workspace()).plan_move_l(
            capture, left=ik.forward(capture).left.translated([.05, 0., 0.]),
            duration_s=5., rate_hz=.4)


def test_movel_rotation_uses_shortest_arc_and_exact_endpoints():
    from igris_ik.robot.trajectory import generate_move_l
    start = HandPoses(Pose([.4, .2, .3], [1, 0, 0, 0]),
                      Pose([.4, -.2, .3], [1, 0, 0, 0]))
    goal = HandPoses(Pose([.4, .2, .3], [-np.sqrt(.5), 0, 0, -np.sqrt(.5)]), start.right)
    path = generate_move_l(start, goal, duration_s=2., rate_hz=10.)
    mid = path.samples[10].left
    np.testing.assert_allclose(mid.wxyz, [np.cos(np.pi/8), 0, 0, np.sin(np.pi/8)], atol=1e-12)
    np.testing.assert_array_equal(mid.position, start.left.position)
    assert abs(np.dot(path.samples[-1].left.wxyz, goal.left.wxyz)) == pytest.approx(1.)
    for duration, rate in ((0., 10.), (-1., 10.), (1., 0.), (np.nan, 10.)):
        with pytest.raises(ValueError):
            generate_move_l(start, goal, duration_s=duration, rate_hz=rate)


def test_joint_trajectory_rejects_duration_that_disagrees_with_sample_grid():
    from igris_ik.robot import ArmJointTrajectory
    with pytest.raises(ValueError, match='duration_s'):
        ArmJointTrajectory(50., np.zeros((7, 31)), .123, 0., 0.)
