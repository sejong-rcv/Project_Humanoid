import json

import pytest

from rcv_worker_replay.traj_file_v2 import load_traj_v2, preflight_static_v2


def _doc(n=3, lift=None, lift_ref=-0.15, schema="rcv_worker_traj/v2"):
    lift = lift if lift is not None else [-0.15, -0.15, -0.15]
    dt = 1 / 15
    return {
        "schema": schema, "episode": "ep_0", "verdict": "UNVERIFIED",
        "joint_names": [f"arm_l_joint{i}" for i in range(1, 8)]
                       + [f"arm_r_joint{i}" for i in range(1, 8)],
        "locked_joints": {"head_joint1": 0.0, "head_joint2": 0.0},
        "lift": {"joint": "lift_joint", "ref": lift_ref, "h_stand": 1.5, "warnings": []},
        "rate_hz": 15.0, "home_q": [0.0] * 14,
        "points": [{"t": i * dt, "q": [0.0] * 14, "qd": [0.0] * 14,
                    "lift": lift[i], "lift_qd": 0.0} for i in range(n)],
    }


def _load(tmp_path, doc):
    p = tmp_path / "ep_0.traj.json"
    p.write_text(json.dumps(doc))
    return load_traj_v2(p)


def test_load_and_preflight_pass(tmp_path):
    t2 = _load(tmp_path, _doc())
    assert t2.lift == [-0.15, -0.15, -0.15] and t2.lift_ref == -0.15
    assert t2.v1.locked_joints["lift_joint"] == -0.15   # preflight 재사용용 주입
    errs = preflight_static_v2(t2, force=True)          # verdict UNVERIFIED → force
    assert errs == []


def test_wrong_schema(tmp_path):
    with pytest.raises(ValueError, match="스키마"):
        _load(tmp_path, _doc(schema="rcv_worker_traj/v1"))


def test_lift_out_of_range(tmp_path):
    t2 = _load(tmp_path, _doc(lift=[-0.26, -0.7, -0.15]))   # -0.7 < 하한 -0.5
    errs = preflight_static_v2(t2, force=True)
    assert any("lift 위치 한계" in e for e in errs)


def test_lift_too_fast(tmp_path):
    t2 = _load(tmp_path, _doc(lift=[-0.45, -0.05, -0.05]))  # 0.4m/(1/15s)=6m/s > 0.5
    errs = preflight_static_v2(t2, force=True)
    assert any("lift 속도 한계" in e for e in errs)


def test_missing_lift_field(tmp_path):
    doc = _doc()
    del doc["points"][1]["lift"]
    with pytest.raises(ValueError, match="lift"):
        _load(tmp_path, doc)


def test_moving_lift_within_limit_passes(tmp_path):
    """0 < v <= 0.5 m/s 인 실제 이동 케이스가 preflight 를 통과해야 한다 (v2 존재 이유)."""
    t2 = _load(tmp_path, _doc(lift=[-0.15, -0.16, -0.17]))   # 0.15 m/s
    assert preflight_static_v2(t2, force=True) == []


def _with_head(doc):
    for i, p in enumerate(doc["points"]):
        p["head"] = [0.3 + 0.001 * i, 0.0]
        p["head_qd"] = [0.0, 0.0] if i == 0 else [0.015, 0.0]
    doc["head"] = {"joints": ["head_joint1", "head_joint2"], "warnings": []}
    return doc


def test_head_track_load_and_preflight(tmp_path):
    t2 = _load(tmp_path, _with_head(_doc()))
    assert t2.head == [[0.3, 0.0], [0.301, 0.0], [0.302, 0.0]]
    assert preflight_static_v2(t2, force=True) == []
    t2 = _load(tmp_path, _doc())               # head 없는 파일 → None
    assert t2.head is None and t2.head_qd is None


def test_head_out_of_limit(tmp_path):
    doc = _with_head(_doc())
    doc["points"][1]["head"] = [0.9, 0.0]      # 0.9 > head_joint1 상한 0.6951
    errs = preflight_static_v2(_load(tmp_path, doc), force=True)
    assert any("head 위치 한계" in e for e in errs)


def test_head_too_fast(tmp_path):
    doc = _with_head(_doc())
    doc["points"][1]["head"] = [0.5, 0.0]      # 0.2rad/(1/15s)=3rad/s > 1.0
    errs = preflight_static_v2(_load(tmp_path, doc), force=True)
    assert any("head 속도 한계" in e for e in errs)


def test_head_qd_too_fast(tmp_path):
    doc = _with_head(_doc())
    doc["points"][1]["head_qd"] = [3.0, 0.0]   # 3 rad/s > HEAD_MAX_VEL 1.0
    errs = preflight_static_v2(_load(tmp_path, doc), force=True)
    assert any("head_qd 한계" in e for e in errs)
