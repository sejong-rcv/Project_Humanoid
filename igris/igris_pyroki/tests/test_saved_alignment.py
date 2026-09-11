from types import SimpleNamespace
import numpy as np
import pytest
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.robot.trajectory import TrajectoryLimits


def setup_planner():
    from igris_pyroki.robot.saved_alignment import SavedAlignmentPlanner
    state = SimpleNamespace(q_joint=np.zeros(31), imu_wxyz=[1, 0, 0, 0], received_at_s=10.)
    class IK:
        sdk_limits = (np.full(31, -3.), np.full(31, 3.))
        blocked = False
        def forward(self, q):
            return HandPoses(Pose([0, .2, 0], [1, 0, 0, 0]), Pose([0, -.2, 0], [1, 0, 0, 0]))
        def check_self_collision_path(self, a, b, **kw):
            return SimpleNamespace(collision_free=not self.blocked, min_collision_distance_m=.008)
    end = np.zeros(31); end[18] = -1.8
    planner = SavedAlignmentPlanner(IK(), np.zeros(31), end, [1, 0, 0, 0],
                                    lambda: state, clock=lambda: 10.)
    return planner, state


def plan(p):
    return p.plan(RobotConfiguration(np.zeros(31)), None, None,
                  TrajectoryLimits(max_joint_velocity_rad_s=.2), rate_hz=100., progress=lambda *x: None)


def test_quarter_path_five_seconds_then_two_second_hold():
    p, _ = setup_planner(); result = plan(p)
    q = result.command.full_q
    assert q.shape == (701, 31)
    assert q[0, 18] == 0
    assert q[250, 18] == pytest.approx(-.225)
    assert np.all(q[500:, 18] == -.45)
    assert np.all(q[:, :15] == 0) and np.all(q[:, 29:] == 0)
    assert result.command.max_joint_velocity_rad_s < .2


@pytest.mark.parametrize('fault', ['stale', 'tilt', 'start', 'collision'])
def test_reject_changed_snapshot_or_collision(fault):
    p, state = setup_planner()
    if fault == 'stale': state.received_at_s = 9.
    if fault == 'tilt': state.imu_wxyz = [np.cos(.1), np.sin(.1), 0, 0]
    if fault == 'start': state.q_joint[18] = .1
    if fault == 'collision': p.ik.blocked = True
    with pytest.raises(RuntimeError): plan(p)


def test_pure_yaw_allowed_but_execute_start_change_rejected():
    p, state = setup_planner(); state.imu_wxyz = [0, 0, 0, 1]
    result = plan(p)
    p.validate_execution(result, RobotConfiguration(np.zeros(31)))
    q = np.zeros(31); q[18] = .1
    with pytest.raises(RuntimeError): p.validate_execution(result, RobotConfiguration(q))


def test_return_collision_is_rechecked():
    p, _ = setup_planner()
    p.ik.blocked = True
    with pytest.raises(RuntimeError): p.validate_return(np.zeros(31), np.zeros(31))


def test_timing_is_rejected_not_silently_sped_up():
    p, _ = setup_planner()
    with pytest.raises(RuntimeError, match='saved_timing_exceeds_limits'):
        p.plan(RobotConfiguration(np.zeros(31)), None, None, TrajectoryLimits(),
               rate_hz=100, progress=lambda *x: None)


def test_execute_rechecks_collision_after_preview():
    p, _ = setup_planner()
    result = plan(p)
    p.ik.blocked = True
    with pytest.raises(RuntimeError, match='saved_path_collision'):
        p.validate_execution(result, RobotConfiguration(np.zeros(31)))
