#!/usr/bin/env python3
"""A. 텔레옵 녹화 청크 pkl → AMASS 스키마 pkl (정규화).

xrobot_teleop_to_robot_w_hand.py --save_pkl_* 청크는 dof 31(목 포함)·root_rot wxyz·fps 라벨(30)이며
프레임은 매 스텝 저장돼 실제 프레임률은 record_meta 로만 복원된다. 이를 AMASS 리타게팅 pkl 과
같은 스키마(dof 29, root_rot xyzw, 30 Hz, local_body_pos 34)로 바꿔 qc_scan/gmr_pkl_pub/
pkl_to_npz 가 구분 없이 먹게 한다.
    python tools/teleop_pkl_to_gmr.py --pkl ../sim_local/box_pickup.pkl --out teleop/box_pickup.pkl
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

import motion_common as mc

TELEOP_SOURCE = "xrobot_teleop_to_robot_w_hand"
NECK_DOF = 2


def normalize_teleop(d, model, data, fps_dst=30.0, src_path=""):
    meta = dict(d.get("record_meta") or {})
    if meta.get("source") != TELEOP_SOURCE:
        raise ValueError(f"텔레옵 청크가 아님: record_meta.source={meta.get('source')!r}")
    root_pos = np.asarray(d["root_pos"], dtype=np.float64)
    root_rot = mc.quat_continuous(np.asarray(d["root_rot"], dtype=np.float64))     # wxyz
    dof = np.asarray(d["dof_pos"], dtype=np.float64)
    n = len(root_pos)
    if dof.shape[1] != 29 + NECK_DOF:
        raise ValueError(f"dof_pos 열 수 {dof.shape[1]} ≠ {29 + NECK_DOF}")
    dof29 = dof[:, :29]
    span = float(meta["record_end_unix"]) - float(meta["record_start_unix"])
    fps_real = (n - 1) / span if (n > 1 and span > 0) else float(meta.get("target_fps", 100.0))

    # FK 라운드트립 (리샘플 전, 목 바디 제외): 관절 순서/루트 규약이 맞는지 증명
    names = mc.mjcf_body_names(model)
    xpos, _ = mc.fk_traj(model, data, root_pos, root_rot, dof29)
    max_err = 0.0
    kb = d.get("keybody_pos_world")
    if kb is not None:
        kb = np.asarray(kb, dtype=np.float64)
        for j, b in enumerate(d["link_body_list"]):
            if b.startswith("Link_Neck") or b not in names:
                continue
            max_err = max(max_err, float(np.abs(xpos[:, names.index(b)] - kb[:, j]).max()))

    t_src = np.arange(n) / fps_real
    t_dst = mc.resample_times(n, fps_real, fps_dst)
    rp = mc.linear_resample(root_pos, t_src, t_dst)
    rq = mc.slerp_resample(root_rot, t_src, t_dst)
    dq = mc.linear_resample(dof29, t_src, t_dst)
    xpos_r, _ = mc.fk_traj(model, data, rp, rq, dq)
    local = mc.quat_rotate_inverse(rq[:, None, :], xpos_r - rp[:, None, :])

    # source 를 바꿔야 gmr_pkl_pub.py 등이 텔레옵(31 dof·keybody_pos_local) 스키마로 오판하지 않는다
    meta.update({"source": "teleop_pkl_to_gmr", "source_original": TELEOP_SOURCE,
                 "source_chunk": str(src_path), "fps_real": float(fps_real),
                 "normalized_by": "teleop_pkl_to_gmr.py", "roundtrip_max_err_m": max_err})
    out = {"fps": float(fps_dst), "root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "dof_pos": dq,
           "local_body_pos": local, "link_body_list": list(names), "record_meta": meta}
    return out, max_err


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--xml", default=str(mc.MJCF_PATH))
    args = ap.parse_args(argv)
    model, data = mc.load_model(args.xml)
    with open(args.pkl, "rb") as f:
        d = pickle.load(f)
    out, err = normalize_teleop(d, model, data, args.fps, args.pkl)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    n = len(out["root_pos"])
    print(f"{args.out}: {n} frames @ {args.fps:.0f} Hz ({(n - 1) / args.fps:.1f}s), "
          f"fps_real={out['record_meta']['fps_real']:.2f}, FK roundtrip max err={err * 1000:.2f} mm")


if __name__ == "__main__":
    main()
