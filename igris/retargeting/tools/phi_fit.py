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


def _rms(errs):
    return float(np.sqrt(np.mean(np.square(errs))))


def _group_rms(names, pred, post, joints, QI, QG, jidx):
    """닫힌형 잔차 RMS — 사후 아핀 전 / 후 / 원시 스칼라 아핀."""
    return {
        "closed_form_rms_rad": _rms([pred[n] - QI[:, jidx[n]] for n in names]),
        "post_affine_rms_rad": _rms([post[n]["a"] * pred[n] + post[n]["b"] - QI[:, jidx[n]] for n in names]),
        "affine_rms_rad": _rms([joints[jidx[n]]["a"] * QG[:, jidx[n]] + joints[jidx[n]]["b"] - QI[:, jidx[n]] for n in names]),
    }


def sha256_of_tables(phi):
    return hashlib.sha256(json.dumps({k: phi[k] for k in ("joints", "closed_form", "root")}, sort_keys=True).encode()).hexdigest()


def fit_pairs(pairs, igris_names, g1_names, min_corr=0.9, min_path=1.0):
    ig_cols = mc.index_map(igris_names, mc.POLICY_JOINT_NAMES)
    g1_cols = mc.index_map(g1_names, [ic.G1_OF[n] for n in mc.POLICY_JOINT_NAMES])
    g1_cols29 = mc.index_map(g1_names, ic.G1_MJ29)      # 닫힌형은 G1 29 열 전체(MuJoCo 순서)가 필요
    loaded = []
    for pr in pairs:
        di, dg = pickle.load(open(pr["igris"], "rb")), pickle.load(open(pr["g1"], "rb"))
        qg_all = np.asarray(dg["dof_pos"])
        qi, qg = np.asarray(di["dof_pos"])[:, ig_cols], qg_all[:, g1_cols]
        assert len(qi) == len(qg), pr["name"]
        loaded.append((pr["name"], qi, qg, qg_all[:, g1_cols29], np.asarray(di["root_pos"]), np.asarray(dg["root_pos"])))
    # 관절별 전역 부호 = 전체 프레임 상관의 부호 (팔꿈치처럼 규약이 반대인 관절을 가정 없이 흡수)
    allI, allG = np.concatenate([x[1] for x in loaded]), np.concatenate([x[2] for x in loaded])
    sign = {n: (1.0 if _corr(allG[:, j], allI[:, j]) >= 0 else -1.0) for j, n in enumerate(mc.POLICY_JOINT_NAMES)}
    kept, excluded, QI, QG, QG29, ZI, ZG, ratios = [], [], [], [], [], [], [], []
    for name, qi, qg, qg29, ri, rg in loaded:
        cf = ic.closed_form_predict(qg29)
        bad = {}
        for j, n in enumerate(mc.POLICY_JOINT_NAMES):
            if n in LIMB_GATE:
                # 닫힌형이 있는 관절(어깨 pitch)은 예측 vs 실제, 나머지는 전역 부호 기준 (분기 플립 검출)
                c = _corr(cf[n], qi[:, j]) if n in cf else _corr(sign[n] * qg[:, j], qi[:, j])
                if c < min_corr:
                    bad[n] = round(c, 3)
        if bad:
            excluded.append({"name": name, "low_corr": bad})
            continue
        kept.append(name); QI.append(qi); QG.append(qg); QG29.append(qg29)
        ZI.append(ri[:, 2]); ZG.append(rg[:, 2])
        if path_len_xy(rg) >= min_path:
            ratios.append(path_len_xy(ri) / path_len_xy(rg))
    QI, QG, QG29 = np.concatenate(QI), np.concatenate(QG), np.concatenate(QG29)
    joints = []
    for j, n in enumerate(mc.POLICY_JOINT_NAMES):
        a, b, r2 = fit_affine(QG[:, j], QI[:, j])
        joints.append({"igris": n, "g1": ic.G1_OF[n], "a": a, "b": b, "r2": r2})
    # 허리·어깨: 닫힌형 예측 → 관절별 사후 아핀 (두 로봇의 영자세 규약 차를 흡수)
    jidx = {n: j for j, n in enumerate(mc.POLICY_JOINT_NAMES)}
    pred = ic.closed_form_predict(QG29)
    post = {n: dict(zip(("a", "b", "r2"), fit_affine(pred[n], QI[:, jidx[n]]))) for n in pred}
    closed_form = {g: {"post": [{"igris": n, **post[n]} for n in names], **({} if g == "waist" else {"tilt_rad": ic.G1_SHOULDER_TILT})}
                   for g, names in ic.GROUPS.items()}
    s_xy = float(np.median(ratios)) if ratios else 1.0
    za, zb, zr2 = fit_affine(np.concatenate(ZG), np.concatenate(ZI))
    phi = {
        "format": "igris-phi/2",
        "joints": joints,
        "closed_form": closed_form,
        "root": {"s_xy": s_xy, "z_a": za, "z_b": zb},
        "intent": {"v_scale": 1.0 / s_xy},
        "wrists": "keyframe_default",
    }
    phi["sha256_of_tables"] = sha256_of_tables(phi)
    shoulders = ic.GROUPS["shoulder_Left"] + ic.GROUPS["shoulder_Right"]
    report = {
        "kept": kept, "excluded": excluded, "frames": int(len(QI)), "n_ratio_clips": len(ratios),
        **{g: _group_rms(names, pred, post, joints, QI, QG, jidx) for g, names in ic.GROUPS.items()},
        "root": {"s_xy": s_xy, "z_a": za, "z_b": zb, "z_r2": zr2},
        # 어깨 6 = 사후 아핀 R² (게이트는 그룹 RMS 로 판정), 팔꿈치 2 = 원시 아핀 R²
        "arm_r2": {**{n: post[n]["r2"] for n in shoulders},
                   **{j["igris"]: j["r2"] for j in joints if "Elbow" in j["igris"]}},
    }
    return phi, report


def decoded_foot_min_z(phi, q_g1_36):
    """phi 로 디코드한 프레임의 두 발 최저 z (T,) — pelvis MJCF FK."""
    dec = ic.PhiDecoder.from_dict(phi)
    model, data = mc.load_model()
    names = mc.mjcf_joint_names(model)
    root_pos, root_quat, joints = dec.decode(q_g1_36)
    _, _, key = mc.keyframe_pose(model)
    dof = np.tile(key, (len(root_pos), 1))
    for n, v in joints.items():
        dof[:, names.index(n)] = v
    h = mc.foot_heights(model, data, mc.foot_support(model), root_pos, root_quat, dof)
    return h.min(axis=1)


def calibrate_root_z(phi, q_g1_36, float_target=0.01):
    """디코드 FK 의 스탠스 발(프레임별 최저 z 의 10 백분위)이 float_target 에 오도록 z_b 만 옮긴다."""
    p10 = float(np.percentile(decoded_foot_min_z(phi, q_g1_36), 10))
    shift = float_target - p10
    phi["root"]["z_b"] = float(phi["root"]["z_b"] + shift)
    p10_after = float(np.percentile(decoded_foot_min_z(phi, q_g1_36), 10))
    return phi, {"p10_before": p10, "p10_after": p10_after, "float_target": float_target, "z_b_shift": shift}


def kept_g1_frames(pairs, kept, g1_names, stride=5):
    """kept 클립의 G1 pkl → 플래너 규약 (T,36) qpos (root_rot 은 xyzw → wxyz)."""
    cols = mc.index_map(g1_names, ic.G1_MJ29)
    out = []
    for pr in pairs:
        if pr["name"] not in kept:
            continue
        d = pickle.load(open(pr["g1"], "rb"))
        out.append(np.concatenate([np.asarray(d["root_pos"]), np.asarray(d["root_rot"])[:, [3, 0, 1, 2]],
                                   np.asarray(d["dof_pos"])[:, cols]], 1)[::stride])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_corr", type=float, default=0.9)
    ap.add_argument("--min_r2_arm", type=float, default=0.95)
    ap.add_argument("--max_rms_shoulder", type=float, default=0.12)
    ap.add_argument("--float", type=float, default=0.01, help="스탠스 발 부유 목표 (m)")
    ap.add_argument("--no_foot_calib", action="store_true")
    a = ap.parse_args()
    pairs = json.loads(Path(a.pairs).read_text())["pairs"]
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    g1_names = mc.mjcf_joint_names(mc.load_model(G1_XML)[0])
    phi, report = fit_pairs(pairs, ig_names, g1_names, a.min_corr)
    if not a.no_foot_calib:      # 관절 아핀이 다리 길이를 바꾸므로 루트 z 는 디코드 FK 발 높이로 다시 맞춘다
        phi, report["foot_calib"] = calibrate_root_z(phi, kept_g1_frames(pairs, set(report["kept"]), g1_names), a.float)
        phi["sha256_of_tables"] = sha256_of_tables(phi)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(phi, indent=1))
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    # 팔 게이트: 어깨는 그룹 사후 아핀 RMS (R² 는 형제 임베디먼트 전제라 여기선 도달 불가), 팔꿈치는 원시 아핀 R²
    shoulder_rms = {g: report[g]["post_affine_rms_rad"] for g in ("shoulder_Left", "shoulder_Right")}
    elbow_r2 = {k: v for k, v in report["arm_r2"].items() if "Elbow" in k}
    fails = []
    if any(v > a.max_rms_shoulder for v in shoulder_rms.values()):
        fails.append(f"GATE FAIL: 어깨 사후 아핀 RMS > {a.max_rms_shoulder} rad")
    if any(v < a.min_r2_arm for v in elbow_r2.values()):
        fails.append(f"GATE FAIL: 팔꿈치 R² < {a.min_r2_arm}")
    if report["n_ratio_clips"] == 0:      # s_xy 가 조용히 1.0 으로 떨어진 경우
        fails.append("GATE FAIL: 루트 보폭비를 낼 보행 clip 없음(경로 ≥ 1 m)")
    print(json.dumps({"root": report["root"], "z_b_calibrated": phi["root"]["z_b"],
                      "foot_calib": report.get("foot_calib"), "waist": report["waist"], "shoulder_rms": shoulder_rms,
                      "elbow_r2": elbow_r2, "shoulder_r2": {k: v for k, v in report["arm_r2"].items() if "Shoulder" in k},
                      "excluded": len(report["excluded"]), "n_ratio_clips": report["n_ratio_clips"],
                      "gate": "fail" if fails else "pass"}, indent=1))
    if fails:
        print("\n".join(fails), file=sys.stderr); sys.exit(1)


if __name__ == "__main__":
    main()
