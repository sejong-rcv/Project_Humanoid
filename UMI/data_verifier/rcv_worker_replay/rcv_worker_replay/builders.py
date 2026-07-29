"""FollowJointTrajectory goal / setup 궤적 빌더.

ROS 메시지 타입만 사용(rclpy 런타임 불필요) — 유닛 테스트 가능.
setup 궤적은 ffw_bringup/joint_trajectory_executor.py 의 quintic 패턴을 따른다.
"""
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS


def _duration(sec_float):
    d = Duration()
    d.sec = int(sec_float)
    d.nanosec = int(round((sec_float - int(sec_float)) * 1e9))
    return d


def build_arm_goal(traj, side, time_scale=1.0, path_tolerance_rad=0.35,
                   goal_tolerance_rad=0.05, goal_time_s=1.0):
    """traj 의 q14 를 좌/우 7개로 갈라 해당 팔 goal 생성. side: 'l'|'r'.

    첫 포인트 time_from_start=0 — setup 단계가 팔을 첫 웨이포인트에 맞춰 두므로
    시작 오차는 ~0 이다(점프 없음).
    """
    names = ARM_L_JOINTS if side == "l" else ARM_R_JOINTS
    sl = slice(0, 7) if side == "l" else slice(7, 14)
    jt = JointTrajectory()
    jt.joint_names = list(names)
    t0 = traj.t[0]
    for t, q, qd in zip(traj.t, traj.q, traj.qd):
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in q[sl]]
        p.velocities = [float(x) / time_scale for x in qd[sl]]
        p.time_from_start = _duration((t - t0) * time_scale)
        jt.points.append(p)
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = jt
    goal.path_tolerance = [JointTolerance(name=n, position=float(path_tolerance_rad))
                           for n in names]
    goal.goal_tolerance = [JointTolerance(name=n, position=float(goal_tolerance_rad))
                           for n in names]
    goal.goal_time_tolerance = _duration(goal_time_s)
    return goal


def build_setup_trajectory(joint_names, start, end, duration_s=5.0, num_points=100):
    """현재 자세 → 목표 자세 quintic 보간(양 끝 속도/가속 0)."""
    jt = JointTrajectory()
    jt.joint_names = list(joint_names)
    for i in range(num_points):
        tau = i / (num_points - 1)
        s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        sd = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / duration_s
        p = JointTrajectoryPoint()
        p.positions = [a + (b - a) * s for a, b in zip(start, end)]
        p.velocities = [(b - a) * sd for a, b in zip(start, end)]
        p.time_from_start = _duration(tau * duration_s)
        jt.points.append(p)
    return jt


def build_setup_goal(joint_names, start, end, duration_s=5.0):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = build_setup_trajectory(joint_names, start, end, duration_s)
    return goal
