"""Φ_enc 역아핀 (IGRIS→G1) 적합 — SONIC 트래커 obs 용 (물리 판정 아님).

phi_igris_29dof.json 의 29 관절 igris↔g1 대응(손목 축 스왑 포함)을 그대로 재사용하고
방향만 뒤집어, 관절별 q_g1 = a·q_igris + b 를 페어 전 프레임 풀에서 적합한다.
forward phi_fit(G1→IGRIS)의 거울.

    conda run -n gmr python tools/fit_phi_enc.py \
        --pairs phi/pairs.json --corr phi/phi_igris_29dof.json --out phi/phi_igris_enc.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import motion_common as mc  # noqa: E402
import phi_fit  # noqa: E402
from igris_codec import CF_JOINTS  # noqa: E402  (허리3+어깨6 닫힌형 역변환 대상)


def fit_enc(pairs, corr_joints, igris_names, g1_names):
    """전 페어 프레임을 풀링해 관절별 역아핀 (x=IGRIS, y=G1).
    허리3+어깨6 은 mode="closed_form" 으로 표시 — PhiEnc 가 위치는 codec 의 닫힌형 역(closed_form_invert)으로
    풀고, 속도/폴백은 여기 적합한 아핀 (a,b) 를 쓴다. 나머지(다리·팔꿈치·손목·발목롤)는 mode="affine"."""
    QI = np.concatenate([np.asarray(pickle.load(open(pr["igris"], "rb"))["dof_pos"]) for pr in pairs])
    QG = np.concatenate([np.asarray(pickle.load(open(pr["g1"], "rb"))["dof_pos"]) for pr in pairs])
    joints = []
    for e in corr_joints:                       # 대응은 phi_igris_29dof.json 그대로, 방향만 반전
        a, b, r2 = phi_fit.fit_affine(QI[:, igris_names.index(e["igris"])], QG[:, g1_names.index(e["g1"])])
        mode = "closed_form" if e["igris"] in CF_JOINTS else "affine"
        joints.append({"g1": e["g1"], "igris": e["igris"], "a": a, "b": b, "r2": r2, "mode": mode})
    return {"format": "igris-phi-enc/2", "joints": joints}, int(len(QI))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="phi/pairs.json")
    ap.add_argument("--corr", default="phi/phi_igris_29dof.json")
    ap.add_argument("--out", default="phi/phi_igris_enc.json")
    a = ap.parse_args()
    pairs = json.loads(Path(a.pairs).read_text())["pairs"]
    corr = json.loads(Path(a.corr).read_text())["joints"]
    ig_names = mc.mjcf_joint_names(mc.load_model()[0])
    g1_names = mc.mjcf_joint_names(mc.load_model(phi_fit.G1_XML)[0])
    phi, frames = fit_enc(pairs, corr, ig_names, g1_names)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(phi, indent=1))
    for e in phi["joints"]:
        print(f'{e["g1"]:28s} <- {e["igris"]:28s} a={e["a"]:+.4f} b={e["b"]:+.4f} r2={e["r2"]:.4f} [{e["mode"]}]')
    print(f'frames={frames} joints={len(phi["joints"])} out={out}')


if __name__ == "__main__":
    main()
