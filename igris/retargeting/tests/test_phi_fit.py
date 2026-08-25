import numpy as np
import pickle

import motion_common as mc
import igris_codec as ic
import phi_fit as pf


def _synthetic_pair(tmp_path, k, T=300, seed=0):
    """G1 관절을 무작위로 만들고 IGRIS 는 알려진 a,b 와 허리 닫힌형으로 생성한 페어 pkl 2개."""
    rng = np.random.default_rng(seed + k)
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    t = np.linspace(0, 6, T)
    qg = np.zeros((T, len(g1_names)))
    for j, n in enumerate(ic.G1_MJ29):      # 손 관절이 오른팔보다 앞서므로 위치가 아니라 이름으로 채운다
        qg[:, g1_names.index(n)] = 0.4 * np.sin(t * (1 + 0.3 * j) + rng.uniform(0, 6))
    qi = np.zeros((T, len(ig_names)))
    for ig, g in ic.G1_OF.items():
        if ig in ic.WAIST:
            continue
        a = -1.0 if "Elbow" in ig else 1.0
        qi[:, ig_names.index(ig)] = a * qg[:, g1_names.index(g)] + 0.1
    p, r, y = ic.waist_g1_to_igris(qg[:, g1_names.index("waist_yaw_joint")], qg[:, g1_names.index("waist_roll_joint")],
                                   qg[:, g1_names.index("waist_pitch_joint")])
    qi[:, ig_names.index("Joint_Waist_Pitch")], qi[:, ig_names.index("Joint_Waist_Roll")], qi[:, ig_names.index("Joint_Waist_Yaw")] = p, r, y
    root_g = np.stack([t * 0.5, np.zeros(T), 0.79 + 0.02 * np.sin(t)], 1)
    root_i = root_g.copy(); root_i[:, :2] *= 1.1; root_i[:, 2] = 1.127 * root_g[:, 2] + 0.0
    pi, pg = tmp_path / f"i{k}.pkl", tmp_path / f"g{k}.pkl"
    pickle.dump({"fps": 50.0, "root_pos": root_i, "dof_pos": qi}, open(pi, "wb"))
    pickle.dump({"fps": 50.0, "root_pos": root_g, "dof_pos": qg}, open(pg, "wb"))
    return {"name": f"clip{k}", "igris": str(pi), "g1": str(pg)}


def test_fit_recovers_known_phi(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(3)]
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    by = {j["igris"]: j for j in phi["joints"]}
    assert abs(by["Joint_Knee_Pitch_Left"]["a"] - 1.0) < 1e-6 and abs(by["Joint_Knee_Pitch_Left"]["b"] - 0.1) < 1e-6
    assert abs(by["Joint_Elbow_Pitch_Right"]["a"] + 1.0) < 1e-6 and by["Joint_Elbow_Pitch_Right"]["r2"] > 0.999
    assert phi["waist"]["mode"] == "closed_form" and report["waist"]["closed_form_rms_rad"] < 1e-9
    assert abs(phi["root"]["s_xy"] - 1.1) < 1e-6 and abs(phi["root"]["z_a"] - 1.127) < 1e-6
    assert abs(phi["intent"]["v_scale"] - 1 / 1.1) < 1e-6 and report["excluded"] == []


def test_branch_flip_clip_excluded(tmp_path):
    pairs = [_synthetic_pair(tmp_path, k) for k in range(3)]
    bad = pickle.load(open(pairs[2]["igris"], "rb"))
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    bad["dof_pos"][:, ig_names.index("Joint_Knee_Pitch_Left")] *= -1.0      # 무릎 분기 플립 흉내
    pickle.dump(bad, open(pairs[2]["igris"], "wb"))
    g1_names = mc.mjcf_joint_names(mc.load_model(pf.G1_XML)[0])
    phi, report = pf.fit_pairs(pairs, ig_names, g1_names)
    assert [e["name"] for e in report["excluded"]] == ["clip2"]
