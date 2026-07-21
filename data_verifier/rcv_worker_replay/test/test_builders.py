import math

from rcv_worker_replay.builders import build_arm_goal, build_setup_goal
from rcv_worker_replay.limits import ARM_L_JOINTS, ARM_R_JOINTS
from rcv_worker_replay.traj_file import TrajFile


def _traj():
    n, dt = 5, 1 / 30
    return TrajFile(
        episode="ep", verdict="PASS",
        joint_names=ARM_L_JOINTS + ARM_R_JOINTS,
        locked_joints={"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0},
        rate_hz=30.0,
        t=[i * dt for i in range(n)],
        q=[[0.01 * i] * 7 + [-0.01 * i] * 7 for i in range(n)],
        qd=[[0.3] * 7 + [-0.3] * 7 for _ in range(n)])


def _tfs(p):
    return p.time_from_start.sec + p.time_from_start.nanosec * 1e-9


def test_arm_goal_split_and_scale():
    g_l = build_arm_goal(_traj(), "l", time_scale=2.0)
    g_r = build_arm_goal(_traj(), "r", time_scale=2.0)
    assert list(g_l.trajectory.joint_names) == ARM_L_JOINTS
    assert list(g_r.trajectory.joint_names) == ARM_R_JOINTS
    assert len(g_l.trajectory.points) == 5
    # 좌/우 분할: q14 의 앞/뒤 7개
    assert g_l.trajectory.points[2].positions[0] == 0.02
    assert g_r.trajectory.points[2].positions[0] == -0.02
    # 시간 스케일: tfs = t * 2, 속도 = qd / 2
    assert abs(_tfs(g_l.trajectory.points[3]) - 3 / 30 * 2.0) < 1e-9
    assert abs(g_l.trajectory.points[0].velocities[0] - 0.15) < 1e-12
    # tolerance 필드
    assert len(g_l.path_tolerance) == 7 and g_l.path_tolerance[0].position == 0.35
    assert len(g_l.goal_tolerance) == 7 and g_l.goal_tolerance[0].position == 0.05
    assert g_l.goal_time_tolerance.sec == 1


def test_arm_goal_default_time_scale_identity():
    # 기본 time_scale(=1.0, --time-scale >= 1.0 불변식의 최소 합법값): 항등 경로 —
    # time_from_start 는 원본 t 델타 그대로, velocities 는 원본 qd 그대로.
    g_l = build_arm_goal(_traj(), "l")
    g_r = build_arm_goal(_traj(), "r")
    for i, p in enumerate(g_l.trajectory.points):
        assert abs(_tfs(p) - i / 30) < 1e-9
        assert all(abs(v - 0.3) < 1e-12 for v in p.velocities)
    for i, p in enumerate(g_r.trajectory.points):
        assert abs(_tfs(p) - i / 30) < 1e-9
        assert all(abs(v - (-0.3)) < 1e-12 for v in p.velocities)


def test_setup_goal_quintic():
    g = build_setup_goal(["a", "b"], [0.0, 1.0], [1.0, 0.0], duration_s=4.0)
    pts = g.trajectory.points
    assert len(pts) == 100
    assert pts[0].positions[0] == 0.0 and abs(pts[-1].positions[0] - 1.0) < 1e-9
    assert pts[-1].positions[1] < 1e-9
    # 양 끝 속도 0 (quintic)
    assert abs(pts[0].velocities[0]) < 1e-9 and abs(pts[-1].velocities[0]) < 1e-9
    assert abs(_tfs(pts[-1]) - 4.0) < 1e-6
    # 중간 지점 s(0.5)=0.5
    mid = pts[49]
    assert abs(mid.positions[0] - 0.5) < 0.02
