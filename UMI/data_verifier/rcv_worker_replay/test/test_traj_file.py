import json

import pytest

from rcv_worker_replay.limits import EXPECTED_JOINT_NAMES
from rcv_worker_replay.traj_file import load_traj, preflight_static


def make_doc(**over):
    n = 4
    dt = 1 / 30
    doc = {
        "schema": "rcv_worker_traj/v1",
        "episode": "ep_t", "verdict": "PASS", "created": "2026-07-10T00:00:00",
        "joint_names": list(EXPECTED_JOINT_NAMES),
        "locked_joints": {"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0},
        "rate_hz": 30.0,
        "points": [{"t": i * dt,
                    "q": [0.001 * i] * 7 + [-0.001 * i] * 7,
                    "qd": [0.0] * 14} for i in range(n)],
    }
    doc.update(over)
    return doc


def write(tmp_path, doc):
    p = tmp_path / "t.traj.json"
    p.write_text(json.dumps(doc))
    return p


def test_load_ok(tmp_path):
    tr = load_traj(write(tmp_path, make_doc()))
    assert tr.episode == "ep_t" and len(tr.t) == 4 and len(tr.q[0]) == 14
    assert preflight_static(tr) == []


def test_home_q_optional(tmp_path):
    tr = load_traj(write(tmp_path, make_doc()))
    assert tr.home_q is None
    tr2 = load_traj(write(tmp_path, make_doc(home_q=[0.1] * 14)))
    assert tr2.home_q == [0.1] * 14


def test_bad_schema(tmp_path):
    with pytest.raises(ValueError):
        load_traj(write(tmp_path, make_doc(schema="other/v9")))


def test_fail_verdict_rejected_unless_force(tmp_path):
    tr = load_traj(write(tmp_path, make_doc(verdict="FAIL")))
    assert any("verdict" in e for e in preflight_static(tr))
    assert preflight_static(tr, force=True) == []


def test_joint_name_mismatch(tmp_path):
    doc = make_doc()
    doc["joint_names"] = list(reversed(doc["joint_names"]))
    tr = load_traj(write(tmp_path, doc))
    assert any("joint_names" in e for e in preflight_static(tr))


def test_position_limit_violation(tmp_path):
    doc = make_doc()
    doc["points"][2]["q"][1] = -0.5  # arm_l_joint2 lower=0.0 위반
    tr = load_traj(write(tmp_path, doc))
    assert any("arm_l_joint2" in e and "위치" in e for e in preflight_static(tr))


def test_velocity_limit_and_time_scale(tmp_path):
    doc = make_doc()
    # point1 에서 0.1 rad 점프 → 0.1/(1/30) = 3.0 rad/s > 2.5
    doc["points"][1]["q"] = [0.1] * 7 + [-0.1] * 7
    doc["points"][2]["q"] = [0.1] * 7 + [-0.1] * 7
    doc["points"][3]["q"] = [0.1] * 7 + [-0.1] * 7
    tr = load_traj(write(tmp_path, doc))
    assert any("속도" in e for e in preflight_static(tr, time_scale=1.0))
    # time_scale 2.0 → 실행 속도 1.5 rad/s 로 감속되어 통과
    assert preflight_static(tr, time_scale=2.0) == []


def test_time_scale_below_one_rejected(tmp_path):
    tr = load_traj(write(tmp_path, make_doc()))
    assert any("time_scale" in e for e in preflight_static(tr, time_scale=0.5))


def test_non_monotonic_t(tmp_path):
    doc = make_doc()
    doc["points"][2]["t"] = doc["points"][1]["t"]
    tr = load_traj(write(tmp_path, doc))
    assert any("단조" in e for e in preflight_static(tr))


def test_qd_corruption_rejected(tmp_path):
    doc = make_doc()
    # rad↔deg 57.3× 실수 시뮬레이션: 정상 qd(0.06 rad/s) × 57.3 = 3.438 rad/s > 2.5
    for p in doc["points"]:
        p["qd"] = [0.06 * 57.3] * 7 + [-0.06 * 57.3] * 7
    tr = load_traj(write(tmp_path, doc))
    assert any("qd" in e for e in preflight_static(tr, time_scale=1.0))


def test_malformed_q_row_rejected(tmp_path):
    doc = make_doc()
    doc["points"][1]["q"] = doc["points"][1]["q"][:13]  # 13개로 절단
    with pytest.raises(ValueError):
        load_traj(write(tmp_path, doc))
