"""lift FollowJointTrajectory goal 빌더 (add-on — builders.py 무수정, rclpy 런타임 불필요)."""
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from rcv_worker_replay.builders import _duration


def build_lift_goal(traj2, time_scale=1.0, path_tolerance_m=0.05,
                    goal_tolerance_m=0.01, goal_time_s=1.0):
    """v2 lift 트랙 → /lift_controller goal. 팔 goal 과 동일 타임베이스 (t−t0)×scale."""
    jt = JointTrajectory()
    jt.joint_names = ["lift_joint"]
    t0 = traj2.t[0]
    for t, v, vd in zip(traj2.t, traj2.lift, traj2.lift_qd):
        p = JointTrajectoryPoint()
        p.positions = [float(v)]
        p.velocities = [float(vd) / time_scale]
        p.time_from_start = _duration((t - t0) * time_scale)
        jt.points.append(p)
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = jt
    goal.path_tolerance = [JointTolerance(name="lift_joint",
                                          position=float(path_tolerance_m))]
    goal.goal_tolerance = [JointTolerance(name="lift_joint",
                                          position=float(goal_tolerance_m))]
    goal.goal_time_tolerance = _duration(goal_time_s)
    return goal


def build_head_goal(traj2, time_scale=1.0, path_tolerance_rad=0.35,
                    goal_tolerance_rad=0.05, goal_time_s=1.0):
    """v2 head 트랙 → /head_controller goal (트랙 존재 시에만 호출). 팔과 동일 타임베이스."""
    jt = JointTrajectory()
    jt.joint_names = ["head_joint1", "head_joint2"]
    t0 = traj2.t[0]
    for t, h, hd in zip(traj2.t, traj2.head, traj2.head_qd):
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in h]
        p.velocities = [float(x) / time_scale for x in hd]
        p.time_from_start = _duration((t - t0) * time_scale)
        jt.points.append(p)
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = jt
    goal.path_tolerance = [JointTolerance(name=n, position=float(path_tolerance_rad))
                           for n in jt.joint_names]
    goal.goal_tolerance = [JointTolerance(name=n, position=float(goal_tolerance_rad))
                           for n in jt.joint_names]
    goal.goal_time_tolerance = _duration(goal_time_s)
    return goal
