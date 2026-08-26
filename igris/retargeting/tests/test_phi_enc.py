"""Φ_enc 역아핀 (IGRIS→G1) 검증 — obs 용, 물리 판정 아님.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_phi_enc.py -q
"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, "tools")
import motion_common as mc  # noqa: E402
import phi_fit  # noqa: E402

ENC = "phi/phi_igris_enc.json"


def test_phi_enc_format_and_r2():
    d = json.load(open(ENC))
    assert d["format"] == "igris-phi-enc/1" and len(d["joints"]) == 29
    for e in d["joints"]:                       # 29 관절 전부 필드 존재
        assert {"g1", "igris", "a", "b", "r2"} <= set(e)
    r2 = {e["g1"]: e["r2"] for e in d["joints"]}
    assert r2["left_knee_joint"] >= 0.9 and r2["left_elbow_joint"] >= 0.9


def test_phi_enc_roundtrip():
    # 스탠딩 게이트 관련 regime(stand→walk) 한 clip 에서 q_g1_pred = a·q_igris+b 가 실제 q_g1 과 RMS<0.1 rad
    d = json.load(open(ENC))
    pairs = json.load(open("phi/pairs.json"))["pairs"]
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    g1_names = mc.mjcf_joint_names(mc.load_model(phi_fit.G1_XML)[0])
    pr = next(p for p in pairs if "stand_to_walk" in p["name"])
    qi = np.asarray(pickle.load(open(pr["igris"], "rb"))["dof_pos"])
    qg = np.asarray(pickle.load(open(pr["g1"], "rb"))["dof_pos"])
    errs = [e["a"] * qi[:, ig_names.index(e["igris"])] + e["b"] - qg[:, g1_names.index(e["g1"])]
            for e in d["joints"]]
    rms = float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
    assert rms < 0.1, rms
