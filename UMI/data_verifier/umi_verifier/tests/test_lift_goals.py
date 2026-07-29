import numpy as np
import pytest

from umi_verifier.lift.goals import correct_frames
from umi_verifier.lift.types import HeadTrajectoryFrame
from umi_verifier.types import Pose


def _frame(z=0.9):
    def p():
        return Pose(pos=np.array([0.5, 0.1, z]), quat=np.array([1.0, 0.0, 0.0, 0.0]))
    return HeadTrajectoryFrame(t=0.0, left_pose=p(), right_pose=p(),
                               head_pose=Pose(np.array([0.1, 0.0, 1.4]),
                                              np.array([1.0, 0.0, 0.0, 0.0])))


def test_roundtrip_and_immutability():
    frames = [_frame(), _frame(1.0)]
    lift = [-0.261, -0.15]
    out = correct_frames(frames, lift, lift_ref=-0.15)
    for fr, g, lv in zip(frames, out, lift):
        # 왕복: goal_z′ + (lift − ref) == 원본 z
        assert g.left_pose.pos[2] + (lv - (-0.15)) == pytest.approx(fr.left_pose.pos[2])
        assert g.left_pose.pos[0] == fr.left_pose.pos[0]            # xy 불변
        assert np.array_equal(g.left_pose.quat, fr.left_pose.quat)  # 회전 불변
    assert frames[0].left_pose.pos[2] == 0.9                        # 원본 불변
    # 스쿼트(lift < ref) 구간에선 goal 이 위로 이동
    assert out[0].left_pose.pos[2] == pytest.approx(0.9 + 0.111)
    assert out[1].left_pose.pos[2] == pytest.approx(1.0)


def test_length_mismatch():
    with pytest.raises(AssertionError):
        correct_frames([_frame()], [0.0, 0.1], -0.15)
