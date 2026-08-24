#!/usr/bin/env python3
"""B. 모션 정제: 지면 정렬 + 지지발 잠금(루트 보정). 관절각은 건드리지 않는다.

텔레옵 리타게팅은 발이 4~5 cm 떠 있고 지지발이 0.05~0.35 m/s 로 미끄러진다(정책이 스텝을 못 내는
원인). 지면은 발 지지점(qc_scan 과 동일 정의) 최저 높이의 10퍼센타일로 맞추고, 지지 중인 발의
xy·yaw 드리프트를 매 프레임 루트의 누적 강체 변환(z축 회전+병진)으로 상쇄한다. 결과는
"지지발 중심 피벗". 비행 프레임은 직전 변환을 유지해 궤적이 끊기지 않는다.
    python tools/clean_motion.py --pkl teleop/box_pickup.pkl --out teleop/box_pickup.clean.pkl
    python tools/clean_motion.py ... --no-skate-fix     # 지면 정렬만 (sim A/B 기준선)
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

import motion_common as mc


def _central_diff(x, fps):
    v = np.zeros_like(x)
    if len(x) < 2:
        return v
    v[1:-1] = (x[2:] - x[:-2]) * fps / 2.0
    v[0] = (x[1] - x[0]) * fps
    v[-1] = (x[-1] - x[-2]) * fps
    return v


def foot_state(model, data, support, root_pos, root_quat, dof, fps):
    names = mc.mjcf_body_names(model)
    fidx = [names.index(n) for n in mc.FOOT_BODY_NAMES]
    xpos, xquat = mc.fk_traj(model, data, root_pos, root_quat, dof)
    xy = xpos[:, fidx, :2]
    yaw = np.stack([np.unwrap(mc.yaw_from_quat(mc.quat_continuous(xquat[:, i]))) for i in fidx], 1)
    h = mc.foot_heights(model, data, support, root_pos, root_quat, dof)
    v = np.linalg.norm(_central_diff(xy, fps), axis=-1)
    return {"h": h, "xy": xy, "yaw": yaw, "v": v}


def stance_mask(h, v, h_max=0.03, v_max=0.25, k=5):
    raw = ((h < h_max) & (v < v_max)).astype(np.int8)
    return median_filter(raw, size=(k, 1), mode="nearest") > 0


def ground_offset(h):
    """전역: 낮은 발 높이의 10퍼센타일 (지면 정합이 좋은 AMASS 류)."""
    return float(np.percentile(h.min(axis=1), 10))


def ground_offset_perframe(h, k=5):
    """프레임별: 매 프레임 낮은 발을 바닥에. 텔레옵 리타게팅은 자세에 따라 발 높이가 ±4 cm 흔들리고
    (기립 +5~7 cm, 웅크림 -2 cm) 비행 구간이 없으므로 '항상 한 발은 접지' 가정이 맞다.
    중앙값(k) + 이동평균(k) 으로 루트 z 에 지터를 넣지 않는다."""
    lo = h.min(axis=1)
    lo = median_filter(lo, size=k, mode="nearest")
    return np.convolve(np.pad(lo, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def skate_fix(root_pos, root_quat, foot_xy, foot_yaw, foot_h, stance):
    """누적 변환 (psi, t): p' = Rz(psi) p + t, q' = q_yaw(psi) ⊗ q. 지지발 드리프트를 매 프레임 상쇄."""
    T = len(root_pos)
    psi, tr = 0.0, np.zeros(3)
    locks = [None, None]                      # (xy_lock, yaw_lock) 보정된 world 기준
    rp_out, rq_out = np.empty_like(root_pos), np.empty_like(root_quat)
    for t in range(T):
        for f in range(2):
            if not stance[t, f]:
                locks[f] = None
        locked = [f for f in range(2) if stance[t, f] and locks[f] is not None]
        if locked:
            # 1) yaw: 잠금점 중심으로 -dyaw 회전
            cur_yaw = np.array([foot_yaw[t, f] + psi for f in locked])
            dyaw = float(np.mean([_wrap(cur_yaw[i] - locks[f][1]) for i, f in enumerate(locked)]))
            pivot = np.mean([locks[f][0] for f in locked], axis=0)
            psi -= dyaw
            tr[:2] = _rotz(-dyaw) @ (tr[:2] - pivot) + pivot
            # 2) xy: 잔여 드리프트 병진
            cur_xy = np.array([_rotz(psi) @ foot_xy[t, f] + tr[:2] for f in locked])
            tr[:2] -= np.mean([cur_xy[i] - locks[f][0] for i, f in enumerate(locked)], axis=0)
        st = [f for f in range(2) if stance[t, f]]
        if st:
            # 3) z: 가장 낮은 지지발 바닥을 0 에 (평균이면 한 발이 관통한다)
            tr[2] -= float(min(foot_h[t, f] + tr[2] for f in st))
        for f in st:
            if locks[f] is None:
                locks[f] = (_rotz(psi) @ foot_xy[t, f] + tr[:2], foot_yaw[t, f] + psi)
        rp_out[t] = np.concatenate([_rotz(psi) @ root_pos[t, :2] + tr[:2], [root_pos[t, 2] + tr[2]]])
        rq_out[t] = mc.quat_mul(mc.quat_from_yaw(psi), root_quat[t])
    return rp_out, rq_out


def stance_speed_stats(v, stance):
    s = v[stance] if stance.any() else np.zeros(1)
    return {"median": float(np.median(s)), "p90": float(np.percentile(s, 90)), "max": float(s.max())}


def _height_stats(h):
    return {"min": float(h.min()), "median": float(np.median(h)), "max": float(h.max())}


def _segments(mask):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append([start, i]); start = None
    return out


def clean(d, model, data, skate=True, h_max=0.03, v_max=0.25, ground="perframe"):
    fps = float(d["fps"])
    rp = np.asarray(d["root_pos"], dtype=np.float64).copy()
    rq = mc.quat_continuous(np.asarray(d["root_rot"], dtype=np.float64)[:, [3, 0, 1, 2]])
    dof = np.asarray(d["dof_pos"], dtype=np.float64)
    support = mc.foot_support(model)

    before = foot_state(model, data, support, rp, rq, dof, fps)
    if ground == "perframe":
        z_off = ground_offset_perframe(before["h"])
    elif ground == "global":
        z_off = np.full(len(rp), ground_offset(before["h"]))
    else:
        raise ValueError(f"ground={ground!r} (perframe|global)")
    rp[:, 2] -= z_off
    h = before["h"] - z_off[:, None]
    stance = stance_mask(h, before["v"], h_max, v_max)
    if skate:
        rp, rq = skate_fix(rp, rq, before["xy"], before["yaw"], h, stance)
    after = foot_state(model, data, support, rp, rq, dof, fps)
    stance_after = stance_mask(after["h"], after["v"], h_max, v_max)

    xpos, _ = mc.fk_traj(model, data, rp, rq, dof)
    local = mc.quat_rotate_inverse(rq[:, None, :], xpos - rp[:, None, :])
    out = dict(d)
    out.update({"root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "local_body_pos": local,
                "record_meta": dict(d.get("record_meta") or {}, cleaned_by="clean_motion.py",
                                    skate_fix=bool(skate), ground=ground, z_offset=float(z_off.mean()))})
    path_len = lambda p: float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())  # noqa: E731
    report = {
        "z_offset": float(z_off.mean()), "z_offset_range": [float(z_off.min()), float(z_off.max())],
        "ground": ground, "skate_fix": bool(skate), "h_max": h_max, "v_max": v_max,
        "stance_speed": {"before": stance_speed_stats(before["v"], stance),
                         "after": stance_speed_stats(after["v"], stance_after)},
        "foot_height": {"before": _height_stats(before["h"]), "after": _height_stats(after["h"])},
        "root_path_len": {"before": path_len(np.asarray(d["root_pos"])), "after": path_len(rp)},
        "stance_segments": {"left": _segments(stance_after[:, 0]), "right": _segments(stance_after[:, 1])},
        "frames": int(len(rp)), "fps": fps,
    }
    return out, report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-skate-fix", dest="skate", action="store_false")
    ap.add_argument("--h_max", type=float, default=0.03)
    ap.add_argument("--v_max", type=float, default=0.25)
    ap.add_argument("--ground", choices=("perframe", "global"), default="perframe",
                    help="perframe: 매 프레임 낮은 발을 바닥에(텔레옵), global: 10퍼센타일 단일 오프셋(AMASS)")
    ap.add_argument("--xml", default=str(mc.MJCF_PATH))
    args = ap.parse_args(argv)
    model, data = mc.load_model(args.xml)
    with open(args.pkl, "rb") as f:
        d = pickle.load(f)
    out, rep = clean(d, model, data, args.skate, args.h_max, args.v_max, args.ground)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    rep_path = Path(args.out).with_suffix(".json")
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    ss = rep["stance_speed"]
    print(f"{args.out}: ground={args.ground} z_off 평균 {rep['z_offset']:+.3f} m "
          f"[{rep['z_offset_range'][0]:+.3f}, {rep['z_offset_range'][1]:+.3f}], 지지발 속도 중앙값 {ss['before']['median']:.3f} → "
          f"{ss['after']['median']:.3f} m/s (p90 {ss['before']['p90']:.3f} → {ss['after']['p90']:.3f}), 리포트 {rep_path}")


if __name__ == "__main__":
    main()
