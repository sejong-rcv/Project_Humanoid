"""페어 코퍼스(같은 clip 의 IGRIS-C pelvis / G1 리타게팅) → phi_igris.json (S0 spec §3.2).

    conda run -n gmr python tools/phi_fit.py --pairs phi/pairs.json --out phi/phi_igris.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import motion_common as mc  # noqa: E402
import igris_codec as ic  # noqa: E402

G1_XML = mc.ROOT / "g1_urdf" / "g1_29dof_with_hand.xml"
LIMB_GATE = tuple(n for n in mc.POLICY_JOINT_NAMES if any(k in n for k in ("Hip_Pitch", "Knee", "Shoulder_Pitch", "Elbow")))


def fit_affine(x, y):
    A = np.stack([x, np.ones_like(x)], 1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - (a * x + b)
    if y.var() < 1e-12:      # 상수 열(죽은/얼어붙은 관절)은 설명할 분산이 없다 → 게이트가 잡도록 R²=0
        return float(a), float(b), 0.0
    r2 = 1.0 - resid.var() / y.var()
    return float(a), float(b), float(r2)


def path_len_xy(p):
    return float(np.linalg.norm(np.diff(np.asarray(p)[:, :2], axis=0), axis=1).sum())


def _corr(x, y):
    if x.std() < 0.05 or y.std() < 0.05:      # 거의 안 움직인 관절은 판정 제외
        return 1.0
    return float(np.corrcoef(x, y)[0, 1])


def fit_pairs(pairs, igris_names, g1_names, min_corr=0.9, min_path=1.0):
    ig_cols = mc.index_map(igris_names, mc.POLICY_JOINT_NAMES)
    g1_cols = mc.index_map(g1_names, [ic.G1_OF[n] for n in mc.POLICY_JOINT_NAMES])
    loaded = []
    for pr in pairs:
        di, dg = pickle.load(open(pr["igris"], "rb")), pickle.load(open(pr["g1"], "rb"))
        qi, qg = np.asarray(di["dof_pos"])[:, ig_cols], np.asarray(dg["dof_pos"])[:, g1_cols]
        assert len(qi) == len(qg), pr["name"]
        loaded.append((pr["name"], qi, qg, np.asarray(di["root_pos"]), np.asarray(dg["root_pos"])))
    # 관절별 전역 부호 = 전체 프레임 상관의 부호 (팔꿈치처럼 규약이 반대인 관절을 가정 없이 흡수)
    allI, allG = np.concatenate([x[1] for x in loaded]), np.concatenate([x[2] for x in loaded])
    sign = {n: (1.0 if _corr(allG[:, j], allI[:, j]) >= 0 else -1.0) for j, n in enumerate(mc.POLICY_JOINT_NAMES)}
    kept, excluded, QI, QG, ZI, ZG, ratios = [], [], [], [], [], [], []
    for name, qi, qg, ri, rg in loaded:
        bad = {}
        for j, n in enumerate(mc.POLICY_JOINT_NAMES):
            if n in LIMB_GATE:
                c = _corr(sign[n] * qg[:, j], qi[:, j])      # clip 안에서 전역 부호와 어긋나면 분기 플립
                if c < min_corr:
                    bad[n] = round(c, 3)
        if bad:
            excluded.append({"name": name, "low_corr": bad})
            continue
        kept.append(name); QI.append(qi); QG.append(qg)
        ZI.append(ri[:, 2]); ZG.append(rg[:, 2])
        if path_len_xy(rg) >= min_path:
            ratios.append(path_len_xy(ri) / path_len_xy(rg))
    QI, QG = np.concatenate(QI), np.concatenate(QG)
    joints = []
    for j, n in enumerate(mc.POLICY_JOINT_NAMES):
        a, b, r2 = fit_affine(QG[:, j], QI[:, j])
        joints.append({"igris": n, "g1": ic.G1_OF[n], "a": a, "b": b, "r2": r2})
    # 허리: 닫힌형 예측 vs 실제
    jw = {n: mc.POLICY_JOINT_NAMES.index(n) for n in ic.WAIST}
    p, r, y = ic.waist_g1_to_igris(QG[:, mc.POLICY_JOINT_NAMES.index("Joint_Waist_Yaw")],
                                   QG[:, mc.POLICY_JOINT_NAMES.index("Joint_Waist_Roll")],
                                   QG[:, mc.POLICY_JOINT_NAMES.index("Joint_Waist_Pitch")])
    pred = {"Joint_Waist_Pitch": p, "Joint_Waist_Roll": r, "Joint_Waist_Yaw": y}
    cf_rms = float(np.sqrt(np.mean([(pred[n] - QI[:, jw[n]]) ** 2 for n in ic.WAIST])))
    af_rms = float(np.sqrt(np.mean([(joints[jw[n]]["a"] * QG[:, jw[n]] + joints[jw[n]]["b"] - QI[:, jw[n]]) ** 2 for n in ic.WAIST])))
    s_xy = float(np.median(ratios)) if ratios else 1.0
    za, zb, zr2 = fit_affine(np.concatenate(ZG), np.concatenate(ZI))
    phi = {
        "format": "igris-phi/1",
        "joints": joints,
        "waist": {"mode": "closed_form", "affine_ref": [joints[jw[n]] for n in ic.WAIST]},
        "root": {"s_xy": s_xy, "z_a": za, "z_b": zb},
        "intent": {"v_scale": 1.0 / s_xy},
        "wrists": "keyframe_default",
    }
    phi["sha256_of_tables"] = hashlib.sha256(json.dumps({k: phi[k] for k in ("joints", "waist", "root")}, sort_keys=True).encode()).hexdigest()
    report = {
        "kept": kept, "excluded": excluded, "frames": int(len(QI)), "n_ratio_clips": len(ratios),
        "waist": {"closed_form_rms_rad": cf_rms, "affine_rms_rad": af_rms},
        "root": {"s_xy": s_xy, "z_a": za, "z_b": zb, "z_r2": zr2},
        "arm_r2": {j["igris"]: j["r2"] for j in joints if "Shoulder" in j["igris"] or "Elbow" in j["igris"]},
    }
    return phi, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_corr", type=float, default=0.9)
    ap.add_argument("--min_r2_arm", type=float, default=0.95)
    a = ap.parse_args()
    pairs = json.loads(Path(a.pairs).read_text())["pairs"]
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    g1_names = mc.mjcf_joint_names(mc.load_model(G1_XML)[0])
    phi, report = fit_pairs(pairs, ig_names, g1_names, a.min_corr)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(phi, indent=1))
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    low = {k: v for k, v in report["arm_r2"].items() if v < a.min_r2_arm}
    print(json.dumps({"root": report["root"], "waist": report["waist"], "excluded": len(report["excluded"]),
                      "n_ratio_clips": report["n_ratio_clips"], "arm_r2_below_gate": low}, indent=1))
    fails = []
    if low:
        fails.append("GATE FAIL: 팔 R² 미달")
    if report["n_ratio_clips"] == 0:      # s_xy 가 조용히 1.0 으로 떨어진 경우
        fails.append("GATE FAIL: 루트 보폭비를 낼 보행 clip 없음(경로 ≥ 1 m)")
    if fails:
        print("\n".join(fails), file=sys.stderr); sys.exit(1)


if __name__ == "__main__":
    main()
