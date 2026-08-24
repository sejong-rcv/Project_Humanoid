import json
import pickle

import numpy as np
import pytest

import clean_motion as cm
import motion_common as mc


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def synth(model, data, n=90, fps=30.0, vx=0.2, yaw_rate=0.0, z_off=0.0):
    """키프레임(접지) 자세를 고정한 채 루트만 움직인다 → 두 발이 통째로 미끄러지는 합성 clip."""
    rp0, rq0, dof0 = mc.keyframe_pose(model)
    t = np.arange(n) / fps
    rp = rp0[None] + np.stack([vx * t, np.zeros(n), np.full(n, z_off)], 1)
    rq = mc.quat_mul(mc.quat_from_yaw(yaw_rate * t), np.tile(rq0, (n, 1)))
    dof = np.tile(dof0, (n, 1))
    xpos, _ = mc.fk_traj(model, data, rp, rq, dof)
    local = mc.quat_rotate_inverse(rq[:, None], xpos - rp[:, None])
    return {"fps": fps, "root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "dof_pos": dof,
            "local_body_pos": local, "link_body_list": mc.mjcf_body_names(model), "record_meta": {}}


def test_stance_mask_median_filter():
    h = np.zeros((10, 2)); v = np.zeros((10, 2))
    h[4, 0] = 0.2                                   # 1프레임 튐은 걸러진다
    m = cm.stance_mask(h, v, k=5)
    assert m.all()
    h[:, 1] = 0.2                                   # 오른발은 내내 공중
    assert not cm.stance_mask(h, v, k=5)[:, 1].any()


def test_ground_offset_and_translation_skate(md):
    model, data = md
    d = synth(model, data, vx=0.2, z_off=0.05)
    rp0, rq0, dof0 = mc.keyframe_pose(model)
    h_key = mc.foot_heights(model, data, mc.foot_support(model), rp0[None], rq0[None], dof0[None]).min()
    out, rep = cm.clean(d, model, data)
    assert abs(rep["z_offset"] - (0.05 + h_key)) < 0.002               # 키프레임 발 높이(≈-6.6 mm) 기준
    assert rep["stance_speed"]["before"]["median"] > 0.15
    assert rep["stance_speed"]["after"]["median"] < 0.01
    assert rep["foot_height"]["after"]["min"] > -0.005
    assert np.allclose(out["dof_pos"], d["dof_pos"])                   # 관절각 불변
    assert np.linalg.norm(out["root_pos"][-1, :2] - out["root_pos"][0, :2]) < 0.01   # 루트가 제자리


def test_yaw_skate_removed(md):
    model, data = md
    d = synth(model, data, vx=0.0, yaw_rate=0.5)
    out, rep = cm.clean(d, model, data)
    q = mc.quat_continuous(out["root_rot"][:, [3, 0, 1, 2]])
    yaw = np.unwrap(mc.yaw_from_quat(q))
    assert abs(yaw[-1] - yaw[0]) < 0.02                                  # 발이 붙었으니 몸도 안 돈다
    assert rep["stance_speed"]["after"]["median"] < 0.01


def test_no_skate_fix_keeps_sliding(md):
    model, data = md
    d = synth(model, data, vx=0.2)
    _, rep = cm.clean(d, model, data, skate=False)
    assert rep["stance_speed"]["after"]["median"] > 0.15


def test_cli_writes_report(md, tmp_path):
    model, data = md
    src = tmp_path / "s.pkl"
    with open(src, "wb") as f:
        pickle.dump(synth(model, data), f)
    out = tmp_path / "s.clean.pkl"
    cm.main(["--pkl", str(src), "--out", str(out)])
    rep = json.loads((tmp_path / "s.clean.json").read_text())
    assert "stance_speed" in rep and out.exists()


def test_perframe_ground_alignment(md):
    """루트 z 가 ±4 cm 로 출렁이는(발이 같이 뜨고 가라앉는) clip → 프레임별 정렬 후 낮은 발이 항상 바닥."""
    model, data = md
    d = synth(model, data, n=120, vx=0.0)
    t = np.arange(120) / 30.0
    d["root_pos"][:, 2] += 0.04 * np.sin(2 * np.pi * t / 2.0)
    out, rep = cm.clean(d, model, data, ground="perframe")
    assert rep["z_offset_range"][1] - rep["z_offset_range"][0] > 0.06
    assert abs(rep["foot_height"]["after"]["min"]) < 0.006
    sup = mc.foot_support(model)
    h = mc.foot_heights(model, data, sup, out["root_pos"], mc.quat_continuous(out["root_rot"][:, [3, 0, 1, 2]]), out["dof_pos"])
    assert np.abs(h.min(axis=1)).max() < 0.006
    _, rep_g = cm.clean(d, model, data, ground="global")
    assert rep_g["z_offset_range"][0] == rep_g["z_offset_range"][1]
