import numpy as np
import pytest

from umi_verifier.cli.convert_to_traj_lift import SCHEMA, _points_v2, build_v2_doc
from umi_verifier.config import load_config
from umi_verifier.lift.scheduler import LiftSchedule, Segment
from umi_verifier.types import IKFrameResult, JOINT_ORDER


def _iks(n):
    return [IKFrameResult(success=True, q=np.full(14, 0.01 * i),
                          pos_err=0.001, rot_err=0.01) for i in range(n)]


def test_points_v2_lift_qd():
    times = [0.0, 1 / 15, 2 / 15]
    lift = np.array([-0.26, -0.26, -0.23])
    pts = _points_v2(times, _iks(3), lift)
    assert pts[0]["qd"] == [0.0] * 14 and pts[0]["lift_qd"] == 0.0
    assert pts[1]["lift_qd"] == pytest.approx(0.0)
    assert pts[2]["lift_qd"] == pytest.approx((-0.23 + 0.26) / (1 / 15))
    assert pts[2]["lift"] == pytest.approx(-0.23)


def test_v2_doc_contract():
    times = [0.0, 1 / 15]
    sched = LiftSchedule(lift=np.array([-0.26, -0.15]),
                         segments=[Segment("plateau", 0, 2, -0.26)], h_stand=1.5)
    doc = build_v2_doc("ep_0", 15.0, [0.0] * 14, -0.15, 1.5901, times, _iks(2), sched)
    assert doc["schema"] == SCHEMA
    assert doc["joint_names"] == JOINT_ORDER
    assert "lift_joint" not in doc["locked_joints"]   # lift 는 잠금이 아니라 트랙
    assert doc["locked_joints"] == {"head_joint1": 0.0, "head_joint2": 0.0}
    assert doc["lift"] == {"joint": "lift_joint", "ref": -0.15, "z_head_base": 1.5901,
                           "h_stand": 1.5, "warnings": []}
    assert [p["lift"] for p in doc["points"]] == [-0.26, -0.15]


def test_umi_lift_yaml_coupling():
    cfg = load_config("config/umi_lift.yaml")
    assert cfg["lift"]["lift_ref"] == cfg["scene"]["lift_position"] == -0.15
    assert cfg["physics"]["lift_limit_margin"] == 0.0
    assert cfg["lerobot"]["columns"]["head_pose"] == "head_pose"
    assert cfg["lift"]["rate_max"] == 0.5
    assert cfg["lift"]["z_head_base"] == pytest.approx(1.5901)   # URDF head 체인 z 합
    assert cfg["head"]["rate_max"] == 1.0          # = traj_file_v2.HEAD_MAX_VEL (커플링)
    assert cfg["head"]["filter_window_s"] == 0.5


def test_points_v2_with_head():
    times = [0.0, 1 / 15]
    lift = np.array([-0.2, -0.2])
    head = np.array([[0.3, 0.0], [0.31, 0.01]])
    head_qd = np.array([[0.0, 0.0], [0.15, 0.15]])
    pts = _points_v2(times, _iks(2), lift, head, head_qd)
    assert pts[0]["head"] == [0.3, 0.0] and pts[1]["head_qd"] == [0.15, 0.15]
    pts = _points_v2(times, _iks(2), lift)          # 기본: head 필드 없음
    assert "head" not in pts[0] and "head_qd" not in pts[0]


def test_v2_doc_head_meta():
    times = [0.0, 1 / 15]
    sched = LiftSchedule(lift=np.array([-0.2, -0.2]),
                         segments=[Segment("plateau", 0, 2, -0.2)], h_stand=1.5)
    meta = {"joints": ["head_joint1", "head_joint2"], "warnings": []}
    doc = build_v2_doc("ep_0", 15.0, None, -0.15, 1.5901, times, _iks(2), sched,
                       head_meta=meta)
    assert doc["head"] == meta
    doc = build_v2_doc("ep_0", 15.0, None, -0.15, 1.5901, times, _iks(2), sched)
    assert "head" not in doc                         # 기본: head 메타 없음
