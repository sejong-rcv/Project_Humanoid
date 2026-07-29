import json
import numpy as np
import pytest

from umi_verifier.export import export_episode
from umi_verifier.types import EpisodeVerdict, IKFrameResult, JOINT_ORDER

CFG = {"scene": {"lift_position": -0.5}}


def _iks(n):
    return [IKFrameResult(success=True, q=np.arange(14, dtype=float) * 0.01 * (i + 1),
                          pos_err=0.001, rot_err=0.01) for i in range(n)]


def _verdict(eid, passed):
    return EpisodeVerdict(episode_id=eid, passed=passed)


def test_pass_roundtrip(tmp_path):
    times = [0.0, 1 / 30, 2 / 30]
    p = export_episode(tmp_path, "ep_0001", _verdict("ep_0001", True), times, _iks(3), CFG, 30.0)
    doc = json.loads(p.read_text())
    assert doc["schema"] == "rcv_worker_traj/v1"
    assert doc["episode"] == "ep_0001" and doc["verdict"] == "PASS"
    assert doc["joint_names"] == JOINT_ORDER
    assert doc["locked_joints"] == {"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0}
    assert doc["rate_hz"] == 30.0
    assert len(doc["points"]) == 3
    # qd: 첫 포인트 0, 이후 (q_i - q_{i-1}) / dt
    assert doc["points"][0]["qd"] == [0.0] * 14
    q0, q1 = np.array(doc["points"][0]["q"]), np.array(doc["points"][1]["q"])
    expect = (q1 - q0) / (times[1] - times[0])
    assert np.allclose(doc["points"][1]["qd"], expect)


def test_fail_not_written(tmp_path):
    p = export_episode(tmp_path, "ep_x", _verdict("ep_x", False), [0.0], _iks(1), CFG, 30.0)
    assert p is None and not list(tmp_path.glob("*.json"))


def test_none_iks_not_written(tmp_path):
    p = export_episode(tmp_path, "ep_y", _verdict("ep_y", True), [0.0], None, CFG, 30.0)
    assert p is None


CFG_HOME = {
    "scene": {"lift_position": -0.15,
              "initial_arm_joints": {
                  "left":  [0.0, 0.0138, 0.0521, -1.3867, -0.0414, -0.4028, -0.0352],
                  "right": [0.0, -0.0138, -0.0521, -1.3867, 0.0414, -0.4028, 0.0352]}},
    "retarget": {"hand_gap_delta_m": -0.0222},
}


def test_home_q_and_retarget_fields(tmp_path):
    p = export_episode(tmp_path, "ep_h", _verdict("ep_h", True), [0.0], _iks(1), CFG_HOME, 30.0)
    doc = json.loads(p.read_text())
    assert doc["home_q"] == ([0.0, 0.0138, 0.0521, -1.3867, -0.0414, -0.4028, -0.0352]
                             + [0.0, -0.0138, -0.0521, -1.3867, 0.0414, -0.4028, 0.0352])
    assert doc["retarget_hand_gap_m"] == -0.0222


def test_home_q_null_without_initial_joints(tmp_path):
    # 구 config(초기자세 미지정)에서도 export 는 깨지지 않는다
    p = export_episode(tmp_path, "ep_n", _verdict("ep_n", True), [0.0], _iks(1), CFG, 30.0)
    doc = json.loads(p.read_text())
    assert doc["home_q"] is None
    assert doc["retarget_hand_gap_m"] == 0.0
