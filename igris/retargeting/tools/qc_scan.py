"""리타게팅 산출물(.pkl) 전량 QC 스캔 → 학습용 segment 화이트리스트.

설계: igris/docs/superpowers/specs/2026-08-21-retarget-qc-design.md

clip 을 통째로 버리지 않는다. 로봇 속도 한계를 넘는 프레임은 0.7% 뿐인데 그 프레임을 하나라도
가진 clip 은 39% 라, clip 단위로 자르면 DanceDB·WEIZMANN 같은 빠른 모션이 통째로 사라진다.
대신 나쁜 프레임을 ±2 프레임 팽창시켜 걷어내고, 남는 1초 이상 구간만 [start, end) 로 내보낸다.

임계값은 --merge 에서만 적용한다. 프레임 단위 원값을 frames.<shard>.npz 에 남기므로 임계를
조이거나 풀 때 3.8 GB 를 다시 읽지 않고 --merge 만 재실행하면 된다.

    python tools/qc_scan.py --jobs 26      # 스캔(샤드 병렬) 후 자동 병합
    python tools/qc_scan.py --merge --float_max 0.03    # 임계만 바꿔 재병합
"""
import argparse
import json
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_XML = ROOT / "GMR" / "assets" / "robros_igris_c_v2_pelvis" / "igris_c_v2_pelvis.xml"
DEFAULT_SRC = ROOT / "retargeted"
DEFAULT_OUT = ROOT / "qc"

# robros.py IGRISC_EXPLICIT_ACTUATOR 의 데이터시트 rated speed (rad/s). 첫 일치가 이긴다.
# Wrist 는 전용 액추에이터 cfg 가 없어 X6-60 값을 잠정 사용한다(스펙 §3.2 참조).
VELOCITY_LIMITS = [
    (r"Hip_Pitch|Knee", 10.4720),
    (r"Hip_Roll", 13.2994),
    (r"Hip_Yaw|Waist_Yaw|Shoulder|Elbow", 16.0221),
    (r"Waist_Roll", 8.6608),
    (r"Waist_Pitch", 15.6655),
    (r"Ankle_Pitch", 18.1383),
    (r"Ankle_Roll", 19.8934),
    (r"Wrist", 16.0221),
    (r"Neck", 10.0),
]

MIN_FRAMES = 30          # 이보다 짧은 clip 은 통째로 리젝
ANKLE_CONTACT_Z = 0.10   # 발목 링크 원점이 발바닥보다 8cm 위 → 이 아래면 접지로 본다


def ground_support_points(model):
    """충돌 지오메트리 정점을 바디 로컬 좌표로 모아 (점, 바디인덱스) 로 돌려준다.

    GMR/scripts/smplx_to_robot_dataset.py 의 동명 함수와 같은 정의여야 한다. 리타게팅이
    HEIGHT_ADJUST 에서 쓴 접지 기준과 QC 가 재는 기준이 다르면 측정 자체가 무의미하다.
    그쪽 모듈은 torch·smplx 를 최상위에서 import 하므로 샤드마다 끌어오지 않으려고 옮겨 적었다.
    """
    pts, bodies = [], []
    for gi in range(model.ngeom):
        gtype = model.geom_type[gi]
        if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if not (model.geom_group[gi] == 2 or model.geom_conaffinity[gi] != 0):
            continue
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[gi]
            adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            verts = model.mesh_vert[adr:adr + num]
        elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
            sx, sy, sz = model.geom_size[gi]
            verts = np.array([[i * sx, j * sy, k * sz]
                              for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        else:
            verts = np.array([[0.0, 0.0, -model.geom_rbound[gi]]])
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[gi])
        pts.append(verts @ rot.reshape(3, 3).T + model.geom_pos[gi])
        bodies.append(np.full(len(verts), model.geom_bodyid[gi]))
    return np.concatenate(pts).astype(np.float64), np.concatenate(bodies)


def joint_limits(model):
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]
    lim = np.array([next(v for p, v in VELOCITY_LIMITS if re.search(p, n)) for n in names])
    return names, lim


def clip_paths(src):
    """결정적 순서. 샤드가 stripe 로 나눠 가지므로 순서가 흔들리면 안 된다."""
    return sorted(str(p) for p in Path(src).rglob("*.pkl"))


def scan_clip(path, model, data, pts, bodies, lim, feet):
    """clip 하나의 스칼라 지표와 프레임 단위 원값(vr, h)을 낸다."""
    try:
        with open(path, "rb") as f:
            m = pickle.load(f)
        rp, rr, dq = m["root_pos"], m["root_rot"], m["dof_pos"]
        fps = float(m["fps"])
    except Exception as e:
        return {"reject": f"{type(e).__name__}: {e}"}, None, None

    T = len(rp)
    if not (rr.shape == (T, 4) and dq.shape[0] == T and dq.shape[1] == len(lim)):
        return {"reject": f"shape {rp.shape}/{rr.shape}/{dq.shape}"}, None, None
    if not np.isfinite(rp).all() or not np.isfinite(rr).all() or not np.isfinite(dq).all():
        return {"reject": "NaN/Inf"}, None, None
    if T < MIN_FRAMES:
        return {"reject": f"T={T} < {MIN_FRAMES}"}, None, None

    # 관절 속도: vr[i] = i-1 → i 전이의 한계 대비 최대 배율. vr[0] 은 전이가 없으므로 0.
    vr = np.zeros(T)
    ratio = (np.abs(np.diff(dq, axis=0)) * fps) / lim
    vr[1:] = ratio.max(axis=1)
    worst_joint = int(ratio.max(axis=0).argmax())

    h = np.empty(T)
    ankle_z = np.empty((T, 2))
    ankle_xy = np.empty((T, 2, 2))
    selfcol = 0
    for i in range(T):
        data.qpos[:3] = rp[i]
        data.qpos[3:7] = rr[i][[3, 0, 1, 2]]      # pkl 은 xyzw, MuJoCo qpos 는 wxyz
        data.qpos[7:] = dq[i]
        mujoco.mj_forward(model, data)
        rows = data.xmat.reshape(-1, 3, 3)[bodies, 2, :]
        h[i] = (data.xpos[bodies, 2] + np.einsum("kj,kj->k", rows, pts)).min()
        ankle_z[i] = data.xpos[feet, 2]
        ankle_xy[i] = data.xpos[feet, :2]
        for c in range(data.ncon):
            b1 = model.geom_bodyid[data.contact.geom1[c]]
            b2 = model.geom_bodyid[data.contact.geom2[c]]
            if b1 and b2:                          # world(0) 접촉은 자기충돌이 아니다
                selfcol += 1
                break

    # 발 미끄러짐: 접지로 본 두 프레임 사이의 발 수평 이동속도
    skate = []
    for k in (0, 1):
        touching = ankle_z[:, k] < ANKLE_CONTACT_Z
        both = touching[:-1] & touching[1:]
        if both.any():
            v = np.linalg.norm(np.diff(ankle_xy[:, k], axis=0), axis=1) * fps
            skate.append(v[both])
    skate = np.concatenate(skate) if skate else np.zeros(1)

    root_v = np.linalg.norm(np.diff(rp, axis=0), axis=1) * fps
    dots = np.abs((rr[:-1] * rr[1:]).sum(1))

    return {
        "reject": None, "T": T, "fps": fps,
        "vr_max": float(vr.max()), "vr_p999": float(np.percentile(vr, 99.9)),
        "worst_joint": worst_joint,
        "h_min": float(h.min()), "h_med": float(np.median(h)), "h_p99": float(np.percentile(h, 99)),
        "skate_p95": float(np.percentile(skate, 95)),
        "selfcol_frac": selfcol / T,
        "root_v_max": float(root_v.max()),
        "root_z_min": float(rp[:, 2].min()), "root_z_max": float(rp[:, 2].max()),
        "quat_norm_err": float(np.abs(np.linalg.norm(rr, axis=1) - 1).max()),
        "quat_flips": int((dots < 0.9).sum()),
    }, vr.astype(np.float32), h.astype(np.float32)


def run_shard(args):
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    pts, bodies = ground_support_points(model)
    names, lim = joint_limits(model)
    feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"Link_Ankle_Roll_{s}")
            for s in ("Left", "Right")]

    shards = Path(args.out) / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    mine = clip_paths(args.src)[args.shard::args.nshards]

    frames, rows = {}, []
    for n, p in enumerate(mine):
        rec, vr, h = scan_clip(p, model, data, pts, bodies, lim, feet)
        rec["path"] = os.path.relpath(p, args.src)
        rec["worst_joint"] = names[rec["worst_joint"]] if rec.get("worst_joint") is not None else None
        rows.append(rec)
        if vr is not None:
            frames[f"vr_{n}"], frames[f"h_{n}"] = vr, h
        if (n + 1) % 100 == 0:
            print(f"[shard {args.shard}] {n + 1}/{len(mine)}", flush=True)

    with open(shards / f"clips.{args.shard}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(shards / f"frames.{args.shard}.npz", **frames)
    print(f"[shard {args.shard}] done {len(rows)} clips", flush=True)


def segments(mask, fps, dilate, min_sec):
    """제거 대상 mask 를 ±dilate 팽창시키고 남는 min_sec 이상 구간을 [s,e) 로 낸다."""
    if dilate:
        mask = np.convolve(mask.astype(int), np.ones(2 * dilate + 1), "same") > 0
    out, i, n, need = [], 0, len(mask), int(round(fps * min_sec))
    while i < n:
        if mask[i]:
            i += 1
            continue
        j = i
        while j < n and not mask[j]:
            j += 1
        if j - i >= need:
            out.append([i, j])
        i = j
    return out


def merge(args):
    out = Path(args.out)
    shards = out / "shards"
    files = sorted(shards.glob("clips.*.jsonl"), key=lambda p: int(p.name.split(".")[1]))
    if not files:
        raise SystemExit(f"샤드 산출물이 없다: {shards}")

    clips, segs = [], []
    for cf in files:
        idx = int(cf.name.split(".")[1])
        npz = np.load(shards / f"frames.{idx}.npz")
        for n, line in enumerate(cf.read_text().splitlines()):
            r = json.loads(line)
            if r["reject"] is None:
                vr, h = npz[f"vr_{n}"], npz[f"h_{n}"]
                bad = (vr > 1.0) | (h > args.float_max) | (h < -args.pen_max)
                r["viol_frac"] = float(bad.mean())
                r["vel_frac"] = float((vr > 1.0).mean())
                r["float_frac"] = float((h > args.float_max).mean())
                r["pen_frac"] = float((h < -args.pen_max).mean())
                s = segments(bad, r["fps"], args.dilate, args.min_sec)
                r["kept_frames"] = sum(e - b for b, e in s)
                r["n_segments"] = len(s)
                if s:
                    segs.append({"path": r["path"], "fps": r["fps"], "segments": s})
            clips.append(r)

    with open(out / "clips.jsonl", "w") as f:
        for r in clips:
            f.write(json.dumps(r) + "\n")
    with open(out / "segments.jsonl", "w") as f:
        for r in segs:
            f.write(json.dumps(r) + "\n")
    (out / "report.md").write_text(report(clips, segs, args))
    ok = [r for r in clips if r["reject"] is None]
    kept = sum(r["kept_frames"] for r in ok)
    total = sum(r["T"] for r in ok)
    print(f"clips {len(clips)} (reject {len(clips) - len(ok)})  "
          f"segments {sum(len(s['segments']) for s in segs)}  "
          f"frames {kept}/{total} = {100 * kept / total:.1f}%")
    print(f"→ {out}/report.md")


def report(clips, segs, args):
    import collections
    ok = [r for r in clips if r["reject"] is None]
    rej = [r for r in clips if r["reject"] is not None]
    total = sum(r["T"] for r in ok)
    kept = sum(r["kept_frames"] for r in ok)
    A = lambda k: np.array([r[k] for r in ok])

    L = [f"# 리타게팅 QC 리포트", "",
         f"- 임계: vel > per-joint limit / 공중부양 > {args.float_max * 100:.0f} cm / "
         f"관통 < −{args.pen_max * 100:.0f} cm, 마스크 ±{args.dilate} 프레임 팽창, 최소 {args.min_sec} s",
         f"- clip {len(clips)} (리젝 {len(rej)}) · 프레임 {total:,}",
         f"- **채택 segment {sum(len(s['segments']) for s in segs):,} 개 / "
         f"프레임 {kept:,} = {100 * kept / total:.1f} %**", ""]

    L += ["## 게이트별 프레임 위반율", "",
          "| 게이트 | 위반 프레임 | 위반 clip |", "|---|---|---|"]
    for label, key in [("vel (속도 한계 초과)", "vel_frac"),
                       (f"float (>{args.float_max * 100:.0f} cm 부양)", "float_frac"),
                       (f"pen (<−{args.pen_max * 100:.0f} cm 관통)", "pen_frac"),
                       ("합집합", "viol_frac")]:
        v = A(key)
        w = np.array([r[key] * r["T"] for r in ok]).sum()
        L.append(f"| {label} | {100 * w / total:.2f} % | {100 * (v > 0).mean():.1f} % |")

    L += ["", "## 지표 분포 (clip 단위)", "", "| 지표 | 중앙 | p95 | 최대 |", "|---|---|---|---|"]
    for label, key in [("관절속도 한계 대비 배율", "vr_max"), ("최저 geom z 중앙 (m)", "h_med"),
                       ("최저 geom z p99 (m)", "h_p99"), ("최저 geom z 최소 (m)", "h_min"),
                       ("발 미끄러짐 p95 (m/s)", "skate_p95"), ("자기충돌 프레임 비율", "selfcol_frac"),
                       ("root 속도 최대 (m/s)", "root_v_max"), ("쿼터니언 부호뒤집힘 (프레임)", "quat_flips")]:
        v = A(key)
        L.append(f"| {label} | {np.median(v):.4g} | {np.percentile(v, 95):.4g} | {v.max():.4g} |")

    L += ["", "## fps 분포", "", "| fps | clip |", "|---|---|"]
    for f, c in sorted(collections.Counter(np.round(A("fps"), 1)).items(), key=lambda x: -x[1])[:12]:
        L.append(f"| {f:.1f} | {c} |")

    L += ["", "## 관절별 최악 원인 (vr_max 를 만든 관절)", "", "| 관절 | clip |", "|---|---|"]
    for j, c in collections.Counter(r["worst_joint"] for r in ok).most_common(10):
        L.append(f"| {j} | {c} |")

    for label, key in [("속도 한계 초과 배율", "vr_max"), ("공중부양 p99", "h_p99"),
                       ("관통 (최저 z)", "h_min"), ("발 미끄러짐 p95", "skate_p95")]:
        rev = key != "h_min"
        top = sorted(ok, key=lambda r: r[key], reverse=rev)[:10]
        L += ["", f"## 최악 clip — {label}", "", "| 값 | 채택 프레임 | clip |", "|---|---|---|"]
        for r in top:
            L.append(f"| {r[key]:.4g} | {r['kept_frames']}/{r['T']} | `{r['path']}` |")

    L += ["", "## 리젝된 clip", ""]
    if rej:
        L += ["| 사유 | clip |", "|---|---|"] + [f"| {r['reject']} | `{r['path']}` |" for r in rej]
    else:
        L.append("없음.")

    L += ["", "## 원본 손상으로 영구 제외 (리타게팅 단계에서 산출물 자체가 없음)", "",
          "| subset | 증상 |", "|---|---|",
          "| BMLmovi (1건) | `ValueError: not enough values to unpack (expected 92, got 2)` — 로딩 단계 |",
          "| KIT (1건) | `Error processing` — 리타게팅 단계 |", "",
          "재시도로 해결되지 않는다. 최종 커버리지 13,409 / 13,411.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--xml", default=str(DEFAULT_XML))
    ap.add_argument("--shard", type=int)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--jobs", type=int, help="샤드 N개를 병렬로 돌리고 병합까지 한다")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--float_max", type=float, default=0.05, help="이 높이 위는 공중부양")
    ap.add_argument("--pen_max", type=float, default=0.02, help="이 깊이 아래는 지면 관통")
    ap.add_argument("--dilate", type=int, default=2, help="위반 프레임 팽창 반경")
    ap.add_argument("--min_sec", type=float, default=1.0, help="이보다 짧은 구간은 버린다")
    a = ap.parse_args()

    if a.jobs:
        procs = [subprocess.Popen([sys.executable, __file__, "--src", a.src, "--out", a.out,
                                   "--xml", a.xml, "--shard", str(i), "--nshards", str(a.jobs)])
                 for i in range(a.jobs)]
        codes = [p.wait() for p in procs]   # any() 는 첫 실패에서 끊겨 나머지가 고아로 남는다
        if any(codes):
            raise SystemExit(f"샤드 실패: {codes}")
        a.merge = True
    if a.merge:
        merge(a)
    elif a.shard is not None:
        run_shard(a)
    else:
        ap.error("--jobs, --shard, --merge 중 하나가 필요하다")


if __name__ == "__main__":
    main()
