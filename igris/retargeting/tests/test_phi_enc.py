"""Φ_enc 역아핀 (IGRIS→G1) 검증 — obs 용, 물리 판정 아님.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_phi_enc.py -q
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

os.chdir(Path(__file__).resolve().parents[1])   # retargeting/ — relative phi/·tools/ paths hold from any cwd
sys.path.insert(0, "tools")
import motion_common as mc  # noqa: E402
import phi_fit  # noqa: E402
from igris_codec import (  # noqa: E402
    waist_g1_to_igris, waist_igris_to_g1,
    shoulder_g1_to_igris, shoulder_igris_to_g1,
    closed_form_invert, PhiDecoder, G1_SHOULDER_TILT,
    G1_IDX, WAIST, GROUPS,
)

ENC = "phi/phi_igris_enc.json"
DEC = "phi/phi_igris_29dof.json"
NINE = list(WAIST) + list(GROUPS["shoulder_Left"]) + list(GROUPS["shoulder_Right"])
IG2G1 = {"Joint_Waist_Pitch": "waist_pitch_joint", "Joint_Waist_Roll": "waist_roll_joint",
         "Joint_Waist_Yaw": "waist_yaw_joint"}
for _S, _s in (("Left", "left"), ("Right", "right")):
    IG2G1[f"Joint_Shoulder_Pitch_{_S}"] = f"{_s}_shoulder_pitch_joint"
    IG2G1[f"Joint_Shoulder_Roll_{_S}"] = f"{_s}_shoulder_roll_joint"
    IG2G1[f"Joint_Shoulder_Yaw_{_S}"] = f"{_s}_shoulder_yaw_joint"


def test_phi_enc_format_and_r2():
    d = json.load(open(ENC))
    assert d["format"] == "igris-phi-enc/2" and len(d["joints"]) == 29
    for e in d["joints"]:                       # 29 관절 전부 필드 존재 (+ mode 마킹)
        assert {"g1", "igris", "a", "b", "r2", "mode"} <= set(e)
    mode = {e["igris"]: e["mode"] for e in d["joints"]}
    assert all(mode[j] == "closed_form" for j in NINE)          # 허리3+어깨6 = 닫힌형
    assert mode["Joint_Ankle_Roll_Left"] == "affine"            # 발목롤은 아핀 유지 (저 R²=진폭, 축 아님)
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


# ---- S3 Phase 1: closed-form inverse (waist/shoulder) ------------------------
# forward = *_g1_to_igris (G1->IGRIS, unfold-canonical), inverse = *_igris_to_g1.
# forward(inverse(igris)) == igris holds exactly on canonical IGRIS (i.e. IGRIS
# produced by the forward from G1-in-range); inverse(forward(g1)) has a genuine
# euler double-cover at |roll|>90deg so we test the well-defined forward-of-inverse.
_RNG = np.random.default_rng(7)


def _rand(rng_lo_hi, n):
    lo, hi = np.array([r[0] for r in rng_lo_hi]), np.array([r[1] for r in rng_lo_hi])
    return lo + (hi - lo) * _RNG.random((n, 3))


def test_waist_forward_inverse_identity():
    g = _rand([(-2.6, 2.6), (-0.5, 0.5), (-0.5, 0.5)], 5000)          # wy, wr, wp
    ig = np.stack(waist_g1_to_igris(g[:, 0], g[:, 1], g[:, 2]), -1)   # canonical p, r, y
    back = np.stack(waist_igris_to_g1(ig[:, 0], ig[:, 1], ig[:, 2]), -1)
    ig2 = np.stack(waist_g1_to_igris(back[:, 0], back[:, 1], back[:, 2]), -1)
    assert np.abs(ig2 - ig).max() < 1e-6


def test_shoulder_forward_inverse_identity():
    ranges = {"Left": [(-3.089, 2.670), (-1.588, 2.2515), (-2.618, 2.618)],
              "Right": [(-3.089, 2.670), (-2.2515, 1.588), (-2.618, 2.618)]}
    for side in ("Left", "Right"):
        g = _rand(ranges[side], 5000)
        ig = np.stack(shoulder_g1_to_igris(g[:, 0], g[:, 1], g[:, 2], side), -1)
        back = np.stack(shoulder_igris_to_g1(ig[:, 0], ig[:, 1], ig[:, 2], side), -1)
        ig2 = np.stack(shoulder_g1_to_igris(back[:, 0], back[:, 1], back[:, 2], side), -1)
        assert np.abs(ig2 - ig).max() < 1e-6, side


def test_shoulder_inverse_near_fold():
    # roll near the +/-90deg fold boundary (r_g1 - t = +/- pi/2): unfold must stay consistent.
    for side in ("Left", "Right"):
        s = 1.0 if side == "Left" else -1.0
        t = s * G1_SHOULDER_TILT
        rolls = t + np.array([np.pi / 2 - 0.02, np.pi / 2 + 0.02, -np.pi / 2 - 0.02, -np.pi / 2 + 0.02])
        p, y = np.full(4, 0.3), np.full(4, 0.2)
        ig = np.stack(shoulder_g1_to_igris(p, rolls, y, side), -1)
        back = np.stack(shoulder_igris_to_g1(ig[:, 0], ig[:, 1], ig[:, 2], side), -1)
        ig2 = np.stack(shoulder_g1_to_igris(back[:, 0], back[:, 1], back[:, 2], side), -1)
        assert np.abs(ig2 - ig).max() < 1e-6, side


def _q29_from_g1(g1dict, n):
    q = np.zeros((n, 29))
    for gn, v in g1dict.items():
        q[:, G1_IDX[gn]] = v
    return q


def test_closed_form_invert_then_forward_identity():
    # (c) forward-codec(closed_form_invert(igris)) == igris on the 9 joints, canonical inputs.
    dec = PhiDecoder(DEC)
    # canonical IGRIS = forward-decode random G1-in-range on the 9 joints.
    g = {"waist_yaw_joint": _RNG.uniform(-2.6, 2.6, 400),
         "waist_roll_joint": _RNG.uniform(-0.5, 0.5, 400),
         "waist_pitch_joint": _RNG.uniform(-0.5, 0.5, 400)}
    for s in ("left", "right"):
        g[f"{s}_shoulder_pitch_joint"] = _RNG.uniform(-2.5, 2.0, 400)
        g[f"{s}_shoulder_roll_joint"] = _RNG.uniform(-1.3, 1.3, 400)   # inside the single-cover branch
        g[f"{s}_shoulder_yaw_joint"] = _RNG.uniform(-2.0, 2.0, 400)
    ig_final = dec.joints(_q29_from_g1(g, 400))                        # {igris: (400,)}
    g1_rec = closed_form_invert({j: ig_final[j] for j in NINE})        # {g1: (400,)}
    ig_rec = dec.joints(_q29_from_g1(g1_rec, 400))
    err = max(np.abs(np.asarray(ig_rec[j]).reshape(-1) - np.asarray(ig_final[j]).reshape(-1)).max() for j in NINE)
    assert err < 1e-6, err


def _load_real_igris():
    pairs = json.load(open("phi/pairs.json"))["pairs"]
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    QI = np.concatenate([np.asarray(pickle.load(open(pr["igris"], "rb"))["dof_pos"]) for pr in pairs])
    return {ig: QI[:, ig_names.index(ig)] for ig in NINE}, len(QI)


def test_roundtrip_rms_closed_form_beats_affine():
    # (d) Phi_dec o Phi_enc round-trip on REAL data: closed-form << affine on waist,
    #     and lower overall on the 9 balance joints.
    qi, n = _load_real_igris()
    dec = PhiDecoder(DEC)
    aff = {e["g1"]: (e["a"], e["b"]) for e in json.load(open(ENC))["joints"]}

    g1_new = closed_form_invert(qi)
    g1_old = {IG2G1[ig]: aff[IG2G1[ig]][0] * qi[ig] + aff[IG2G1[ig]][1] for ig in NINE}
    out_new = dec.joints(_q29_from_g1(g1_new, n))
    out_old = dec.joints(_q29_from_g1(g1_old, n))

    def rms(out, joints):
        e = np.concatenate([np.asarray(out[j]).reshape(-1) - qi[j] for j in joints])
        return float(np.sqrt(np.mean(e ** 2)))

    waist_new, waist_old = rms(out_new, list(WAIST)), rms(out_old, list(WAIST))
    all_new, all_old = rms(out_new, NINE), rms(out_old, NINE)
    # waist: exact self-consistency (essentially 0) vs a substantial affine residual.
    assert waist_new < 1e-6 < 0.03 < waist_old, (waist_new, waist_old)
    # overall 9 joints: closed-form lower than affine (shoulders are exact off the
    # ~0.2% euler-fold frames; those alone keep it from being 0).
    assert all_new < all_old, (all_new, all_old)
