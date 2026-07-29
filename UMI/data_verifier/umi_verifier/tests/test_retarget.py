import numpy as np

from umi_verifier.retarget import retarget_hand_gap
from umi_verifier.types import Pose, TrajectoryFrame


def _frame(lpos, rpos):
    return TrajectoryFrame(
        t=0.0,
        left_pose=Pose(pos=np.asarray(lpos, float), quat=np.array([1.0, 0, 0, 0])),
        right_pose=Pose(pos=np.asarray(rpos, float), quat=np.array([0.0, 0, 1, 0])),
        left_grip=0.3, right_grip=0.7)


def test_gap_shrinks_exactly():
    f = _frame([0.4, 0.1, 0.8], [0.4, -0.1, 0.8])   # 손간거리 0.2, 축 = -y
    out, skipped = retarget_hand_gap([f], -0.0222)
    assert skipped == 0
    d = np.linalg.norm(out[0].right_pose.pos - out[0].left_pose.pos)
    assert abs(d - (0.2 - 0.0222)) < 1e-12


def test_direction_and_midpoint_preserved():
    f = _frame([0.1, 0.2, 0.3], [0.5, -0.1, 0.9])
    u0 = f.right_pose.pos - f.left_pose.pos
    mid0 = (f.left_pose.pos + f.right_pose.pos) / 2
    retarget_hand_gap([f], -0.0222)
    u1 = f.right_pose.pos - f.left_pose.pos
    assert np.allclose(np.cross(u0, u1), 0, atol=1e-12)      # 같은 축
    assert np.dot(u0, u1) > 0                                 # 같은 방향
    assert np.allclose((f.left_pose.pos + f.right_pose.pos) / 2, mid0, atol=1e-12)


def test_quat_and_grip_untouched():
    f = _frame([0.4, 0.1, 0.8], [0.4, -0.1, 0.8])
    retarget_hand_gap([f], -0.0222)
    assert np.array_equal(f.left_pose.quat, [1.0, 0, 0, 0])
    assert np.array_equal(f.right_pose.quat, [0.0, 0, 1, 0])
    assert f.left_grip == 0.3 and f.right_grip == 0.7


def test_degenerate_frame_skipped():
    f = _frame([0.4, 0.01, 0.8], [0.4, -0.01, 0.8])   # 거리 0.02 <= |−0.0222|
    before = f.left_pose.pos.copy()
    out, skipped = retarget_hand_gap([f], -0.0222)
    assert skipped == 1
    assert np.array_equal(f.left_pose.pos, before)


def test_zero_delta_noop():
    f = _frame([0.4, 0.1, 0.8], [0.4, -0.1, 0.8])
    before_l, before_r = f.left_pose.pos.copy(), f.right_pose.pos.copy()
    out, skipped = retarget_hand_gap([f], 0.0)
    assert skipped == 0
    assert np.array_equal(f.left_pose.pos, before_l)
    assert np.array_equal(f.right_pose.pos, before_r)
