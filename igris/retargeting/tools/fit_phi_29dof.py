"""배포용 29-dof 코덱 적합 = 기존 23 정책관절(아핀 + 허리·어깨 닫힌형) + 손목 6 아핀.

손목은 타깃 정책이 손목을 쓰는 배포용(다른 사람의 29-dof 정책)에서만 의미. 손목 G1↔IGRIS 대응은
축 명명이 다를 수 있어(X2 는 yaw↔roll swap) 같은 쪽 안에서 최대 |상관| 로 데이터가 고르게 한다.

출력: phi/phi_igris_29dof.json (format igris-phi/2, joints 29개), phi/phi_igris_29dof.report.json
사용: conda run -n gmr python tools/fit_phi_29dof.py
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motion_common as mc  # noqa: E402
import igris_codec as ic  # noqa: E402
import phi_fit  # noqa: E402
from phi_fit import fit_affine, fit_pairs, calibrate_root_z, kept_g1_frames, _corr  # noqa: E402

WRIST_IG = ("Joint_Wrist_Yaw_Left", "Joint_Wrist_Roll_Left", "Joint_Wrist_Pitch_Left",
            "Joint_Wrist_Yaw_Right", "Joint_Wrist_Roll_Right", "Joint_Wrist_Pitch_Right")
G1_WRIST = {"Left": ("left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"),
            "Right": ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")}


def fit_wrists(pairs, kept, ig_names, g1_names):
    ig_map = {n: i for i, n in enumerate(ig_names)}
    g1_map = {n: i for i, n in enumerate(g1_names)}
    QI = {n: [] for n in WRIST_IG}
    QG = {g: [] for side in G1_WRIST for g in G1_WRIST[side]}
    for pr in pairs:
        if pr["name"] not in kept:
            continue
        qi = np.asarray(pickle.load(open(pr["igris"], "rb"))["dof_pos"])
        qg = np.asarray(pickle.load(open(pr["g1"], "rb"))["dof_pos"])
        for n in WRIST_IG:
            QI[n].append(qi[:, ig_map[n]])
        for side in G1_WRIST:
            for g in G1_WRIST[side]:
                QG[g].append(qg[:, g1_map[g]])
    QI = {n: np.concatenate(v) for n, v in QI.items()}
    QG = {g: np.concatenate(v) for g, v in QG.items()}
    entries = []
    for n in WRIST_IG:
        side = "Left" if n.endswith("Left") else "Right"
        # 같은 쪽 3축 중 최대 |상관| G1 손목을 소스로 (축 swap 을 데이터가 흡수)
        best = max(G1_WRIST[side], key=lambda g: abs(_corr(QG[g], QI[n])))
        a, b, r2 = fit_affine(QG[best], QI[n])
        entries.append({"igris": n, "g1": best, "a": a, "b": b, "r2": r2,
                        "corr": round(_corr(QG[best], QI[n]), 3), "std_rad": round(float(QI[n].std()), 4)})
    return entries, int(len(next(iter(QI.values()))))


def main():
    phi_dir = mc.ROOT / "phi"
    pairs = json.loads((phi_dir / "pairs.json").read_text())["pairs"]
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    g1_names = mc.mjcf_joint_names(mc.load_model(phi_fit.G1_XML)[0])

    # 1) 기존 23-dof (아핀 + 닫힌형) 재적합 (현 pelvis xml 데이터)
    phi, report = fit_pairs(pairs, ig_names, g1_names)
    phi, report["foot_calib"] = calibrate_root_z(phi, kept_g1_frames(pairs, set(report["kept"]), g1_names))

    # 2) 손목 6 아핀 추가
    wrist, wrist_frames = fit_wrists(pairs, set(report["kept"]), ig_names, g1_names)
    phi["joints"] = phi["joints"] + wrist
    phi["wrists"] = {"mode": "affine",
                     "note": "per-joint affine q_igris=a*q_g1+b; G1 source = max|corr| within same side (axis swap absorbed)",
                     "entries": wrist}
    report["wrists"] = {"frames": wrist_frames, "table": wrist}

    # sha 재계산
    phi["sha256_of_tables"] = hashlib.sha256(
        json.dumps({k: phi[k] for k in ("joints", "closed_form", "root") if k in phi}, sort_keys=True).encode()).hexdigest()

    (phi_dir / "phi_igris_29dof.json").write_text(json.dumps(phi, indent=2))
    (phi_dir / "phi_igris_29dof.report.json").write_text(json.dumps(report, indent=1))
    print(f"29-dof 코덱 -> {phi_dir/'phi_igris_29dof.json'}  (joints {len(phi['joints'])})")
    print("손목 아핀 (igris <= g1 | a, b, corr, std):")
    for e in wrist:
        print(f"  {e['igris']:24s} <= {e['g1']:22s} a={e['a']:+.4f} b={e['b']:+.4f} corr={e['corr']:+.3f} std={e['std_rad']}")


if __name__ == "__main__":
    main()
