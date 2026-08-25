import json
import sys

import numpy as np
import pickle
import pytest

import motion_common as mc
import igris_codec as ic
import phi_fit as pf


POST = {"Joint_Waist_Pitch": (1.0, 0.163), "Joint_Shoulder_Roll_Left": (0.9, 0.0)}


def _synthetic_pair(tmp_path, k, T=300, seed=0):
    """G1 관절을 무작위로 만들고 IGRIS 는 알려진 a,b 와 허리·어깨 닫힌형+사후 아핀으로 생성한 페어 pkl 2개."""
    rng = np.random.default_rng(seed + k)
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    t = np.linspace(0, 6, T)
    qg = np.zeros((T, len(g1_names)))
    for j, n in enumerate(ic.G1_MJ29):      # 손 관절이 오른팔보다 앞서므로 위치가 아니라 이름으로 채운다
        qg[:, g1_names.index(n)] = 0.4 * np.sin(t * (1 + 0.3 * j) + rng.uniform(0, 6))
    pred = ic.closed_form_predict(qg[:, mc.index_map(g1_names, ic.G1_MJ29)])
    qi = np.zeros((T, len(ig_names)))
    for ig, g in ic.G1_OF.items():
        if ig in pred:                      # 허리 3 + 어깨 6 = 닫힌형 예측에 알려진 사후 아핀
            a, b = POST.get(ig, (1.0, 0.0))
            qi[:, ig_names.index(ig)] = a * pred[ig] + b
        else:
            a = -1.0 if "Elbow" in ig else 1.0
            qi[:, ig_names.index(ig)] = a * qg[:, g1_names.index(g)] + 0.1
    root_g = np.stack([t * 0.5, np.zeros(T), 0.79 + 0.02 * np.sin(t)], 1)
    root_i = root_g.copy(); root_i[:, :2] *= 1.1; root_i[:, 2] = 1.127 * root_g[:, 2] + 0.0
    pi, pg = tmp_path / f"i{k}.pkl", tmp_path / f"g{k}.pkl"
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))        # root_rot 은 AMASS 스키마와 같은 xyzw
    pickle.dump({"fps": 50.0, "root_pos": root_i, "root_rot": quat, "dof_pos": qi}, open(pi, "wb"))
    pickle.dump({"fps": 50.0, "root_pos": root_g, "root_rot": quat, "dof_pos": qg}, open(pg, "wb"))
    return {"name": f"clip{k}", "igris": str(pi), "g1": str(pg)}


def test_fit_recovers_known_phi(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(3)]
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    by = {j["igris"]: j for j in phi["joints"]}
    assert abs(by["Joint_Knee_Pitch_Left"]["a"] - 1.0) < 1e-6 and abs(by["Joint_Knee_Pitch_Left"]["b"] - 0.1) < 1e-6
    assert abs(by["Joint_Elbow_Pitch_Right"]["a"] + 1.0) < 1e-6 and by["Joint_Elbow_Pitch_Right"]["r2"] > 0.999
    assert max(report[g]["post_affine_rms_rad"] for g in ic.GROUPS) < 1e-9
    assert abs(phi["root"]["s_xy"] - 1.1) < 1e-6 and abs(phi["root"]["z_a"] - 1.127) < 1e-6
    assert abs(phi["intent"]["v_scale"] - 1 / 1.1) < 1e-6 and report["excluded"] == []
    cf = phi["closed_form"]
    wp = {e["igris"]: e for e in cf["waist"]["post"]}["Joint_Waist_Pitch"]
    assert abs(wp["a"] - 1.0) < 1e-6 and abs(wp["b"] - 0.163) < 1e-6
    sr = {e["igris"]: e for e in cf["shoulder_Left"]["post"]}["Joint_Shoulder_Roll_Left"]
    assert abs(sr["a"] - 0.9) < 1e-6 and sr["r2"] > 0.999 and phi["format"] == "igris-phi/2"


def test_branch_flip_clip_excluded(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(3)]
    bad = pickle.load(open(pairs[2]["igris"], "rb"))
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    bad["dof_pos"][:, ig_names.index("Joint_Knee_Pitch_Left")] *= -1.0      # 무릎 분기 플립 흉내
    pickle.dump(bad, open(pairs[2]["igris"], "wb"))
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    assert [e["name"] for e in report["excluded"]] == ["clip2"]


def test_dead_column_r2_zero():
    """상수 열은 resid.var()=0 이라 예전엔 R²=1 로 게이트를 통과했다."""
    a, b, r2 = pf.fit_affine(np.linspace(0, 1, 50), np.full(50, 0.3))
    assert r2 == 0.0 and abs(a) < 1e-9 and abs(b - 0.3) < 1e-9


def test_no_ratio_clips_fails_gate(tmp_path, capsys, monkeypatch):
    """보폭비 표본이 없으면 s_xy 가 조용히 1.0 이 되므로 CLI 가 실패해야 한다."""
    pairs = [_synthetic_pair(tmp_path, k) for k in range(2)]
    for pr in pairs:                                    # xy 경로를 1 m 아래(3.0 → 0.3)로 줄인다
        for key in ("igris", "g1"):
            d = pickle.load(open(pr[key], "rb"))
            d["root_pos"][:, 0] *= 0.1
            pickle.dump(d, open(pr[key], "wb"))
    pj = tmp_path / "pairs.json"
    pj.write_text(json.dumps({"pairs": pairs, "excluded": []}))
    monkeypatch.setattr(sys, "argv", ["phi_fit.py", "--pairs", str(pj), "--out", str(tmp_path / "phi.json")])
    with pytest.raises(SystemExit) as e:
        pf.main()
    assert e.value.code == 1
    cap = capsys.readouterr()
    assert '"n_ratio_clips": 0' in cap.out and "보행 clip 없음" in cap.err


def test_calibrate_root_z_puts_stance_feet_at_float(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(2)]
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    # G1 기립 기본자세 프레임 50개를 디코드 → 발 높이 p10 이 정확히 float_target 에 오도록 z_b 이동
    q = np.zeros((50, 36)); q[:, 2] = ic.G1_DEFAULT_HEIGHT; q[:, 3] = 1.0; q[:, 7:] = ic.G1_DEFAULT29
    phi2, info = pf.calibrate_root_z(dict(phi, root=dict(phi["root"])), q, float_target=0.01)
    assert abs(info["p10_after"] - 0.01) < 1e-6
    assert abs(phi2["root"]["z_b"] - phi["root"]["z_b"] - info["z_b_shift"]) < 1e-9
    assert abs(info["z_b_shift"] - (0.01 - info["p10_before"])) < 1e-9
