#!/usr/bin/env python3
"""C. AMASS 스키마 pkl(들) → 로브로스 학습 NPZ (robros_lab NpzMotionReferenceSource 계약).

계약은 igris_c_isaacsim_public/motion/recorded_arms.npz 에서 실측: 쿼터니언 wxyz, 50 Hz,
body_pos_b = R_baseᵀ(p − p_base), lin_vel_w ≈ 중앙차분, clip_weights = 프레임 수, 바디 34 = Isaac Lab 순서.
    python tools/pkl_to_npz.py teleop/box_pickup.clean.pkl --out npz/box_pickup_clean.npz --check
    python tools/pkl_to_npz.py --check-only npz/box_pickup_clean.npz
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

import motion_common as mc

REQUIRED = ("fps", "joint_pos", "joint_vel", "joint_names", "body_names", "body_pos_w", "body_quat_w",
            "body_lin_vel_w", "body_ang_vel_w", "body_pos_b", "body_quat_b", "body_lin_vel_b",
            "body_ang_vel_b", "local_frame_body_name", "clip_offsets", "clip_names", "clip_weights")
AUX = ("wrist_hand_joint_names", "wrist_hand_joint_pos", "wrist_hand_joint_vel")


def load_amass_pkl(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    rq = mc.quat_continuous(np.asarray(d["root_rot"], dtype=np.float64)[:, [3, 0, 1, 2]])
    return {"fps": float(d["fps"]), "root_pos": np.asarray(d["root_pos"], dtype=np.float64),
            "root_quat": rq, "dof": np.asarray(d["dof_pos"], dtype=np.float64)}


def resample_clip(clip, fps_dst=50.0, start=0, end=None):
    end = len(clip["root_pos"]) if end is None else end
    rp, rq, dof = clip["root_pos"][start:end], clip["root_quat"][start:end], clip["dof"][start:end]
    t_src = np.arange(len(rp)) / clip["fps"]
    t_dst = mc.resample_times(len(rp), clip["fps"], fps_dst)
    return mc.linear_resample(rp, t_src, t_dst), mc.slerp_resample(rq, t_src, t_dst), mc.linear_resample(dof, t_src, t_dst)


def _central_diff(x, dt):
    v = np.zeros_like(x)
    v[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    v[0] = (x[1] - x[0]) / dt
    v[-1] = (x[-1] - x[-2]) / dt
    return v


def build_arrays(model, data, root_pos, root_quat, dof, fps):
    dt = 1.0 / fps
    jmap = mc.index_map(mc.mjcf_joint_names(model), mc.POLICY_JOINT_NAMES)
    bmap = mc.index_map(mc.mjcf_body_names(model), mc.NPZ_BODY_NAMES)
    xpos, xquat = mc.fk_traj(model, data, root_pos, root_quat, dof)
    pos_w = xpos[:, bmap]
    quat_w = np.stack([mc.quat_continuous(xquat[:, i]) for i in bmap], axis=1)
    lin_w = _central_diff(pos_w, dt)
    ang_w = np.stack([mc.quat_angvel_world(quat_w[:, k], dt) for k in range(quat_w.shape[1])], axis=1)
    b = mc.NPZ_BODY_NAMES.index(mc.ANCHOR_BODY_NAME)
    qb, pb = quat_w[:, b:b + 1], pos_w[:, b:b + 1]
    quat_b = np.stack([mc.quat_continuous(q) for q in np.moveaxis(mc.quat_mul(mc.quat_conj(qb), quat_w), 1, 0)], axis=1)
    joint_pos = dof[:, jmap]
    f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    return {
        "joint_pos": f32(joint_pos), "joint_vel": f32(_central_diff(joint_pos, dt)),
        "body_pos_w": f32(pos_w), "body_quat_w": f32(quat_w), "body_lin_vel_w": f32(lin_w), "body_ang_vel_w": f32(ang_w),
        "body_pos_b": f32(mc.quat_rotate_inverse(qb, pos_w - pb)), "body_quat_b": f32(quat_b),
        "body_lin_vel_b": f32(mc.quat_rotate_inverse(qb, lin_w)), "body_ang_vel_b": f32(mc.quat_rotate_inverse(qb, ang_w)),
    }


def pack_clips(clips, sources, fps=50.0):
    """clips: [(name, arrays, weight_mult)]. 시계열은 프레임 축으로 이어 붙이고 오프셋을 기록한다."""
    keys = list(clips[0][1].keys())
    out = {k: np.concatenate([c[1][k] for c in clips], axis=0) for k in keys}
    lengths = [len(c[1]["joint_pos"]) for c in clips]
    out.update({
        "fps": np.float32(fps),
        "joint_names": np.array(mc.POLICY_JOINT_NAMES), "body_names": np.array(mc.NPZ_BODY_NAMES),
        "clip_offsets": np.array([0] + list(np.cumsum(lengths)), dtype=np.int64),
        "clip_names": np.array([c[0] for c in clips]),
        "clip_weights": np.array([n * c[2] for n, c in zip(lengths, clips)], dtype=np.float32),
        "local_frame_body_name": np.array(mc.ANCHOR_BODY_NAME),
        "source_motion_library": np.array(";".join(str(s) for s in sources)),
    })
    return out


def check_npz(path):
    errs = []
    try:
        d = np.load(path, allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        return [f"load: {e}"]
    missing = [k for k in REQUIRED if k not in d.files]
    if missing:
        return [f"missing keys: {missing}"]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    if not np.isfinite(fps) or fps <= 0:
        errs.append(f"fps {fps}")
    T = d["joint_pos"].shape[0]
    series = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w",
              "body_pos_b", "body_quat_b", "body_lin_vel_b", "body_ang_vel_b"]
    for k in series:
        a = d[k]
        if a.shape[0] != T:
            errs.append(f"{k} frames {a.shape[0]} != {T}")
        if not np.isfinite(a).all():
            errs.append(f"{k} non-finite")
    J, B = len(d["joint_names"]), len(d["body_names"])
    for k in ("joint_pos", "joint_vel"):
        if d[k].ndim != 2 or d[k].shape[1] != J:
            errs.append(f"{k} shape {d[k].shape} vs joints {J}")
    for k, w in (("body_pos_w", 3), ("body_quat_w", 4), ("body_lin_vel_w", 3), ("body_ang_vel_w", 3),
                 ("body_pos_b", 3), ("body_quat_b", 4), ("body_lin_vel_b", 3), ("body_ang_vel_b", 3)):
        if d[k].ndim != 3 or d[k].shape[1:] != (B, w):
            errs.append(f"{k} shape {d[k].shape} vs (T,{B},{w})")
    anchor = str(np.asarray(d["local_frame_body_name"]).reshape(-1)[0])
    names = [str(n) for n in d["body_names"]]
    if anchor not in names:
        errs.append(f"anchor {anchor!r} not in body_names")
    elif d["body_quat_w"].ndim == 3 and d["body_quat_w"].shape[1] == B:
        n = np.linalg.norm(d["body_quat_w"][:, names.index(anchor)], axis=-1)
        if np.any(n <= np.finfo(np.float32).eps):
            errs.append("zero-norm anchor quaternion")
    if [str(n) for n in d["joint_names"]] != list(mc.POLICY_JOINT_NAMES):
        errs.append("joint_names != POLICY_JOINT_NAMES")
    off = d["clip_offsets"]
    if off[0] != 0 or off[-1] != T or np.any(np.diff(off) <= 0):
        errs.append(f"clip_offsets {off.tolist()} vs T={T}")
    if not (len(d["clip_names"]) == len(d["clip_weights"]) == len(off) - 1):
        errs.append("clip_names/clip_weights/clip_offsets length mismatch")
    have_aux = [k for k in AUX if k in d.files]
    if have_aux and len(have_aux) != len(AUX):
        errs.append(f"auxiliary keys partial: {have_aux}")
    return errs


def iter_inputs(pkls, segments_path=None, segments_root=None, weights=None):
    """(name, path, start, end, weight_mult) 목록. segments 의 path 는 segments_root 기준 상대경로."""
    weights = weights or {}
    items = [(Path(p).stem, str(p), 0, None) for p in pkls]
    if segments_path:
        root = Path(segments_root) if segments_root else mc.ROOT / "retargeted"
        for line in Path(segments_path).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            stem = Path(rec["path"]).stem
            for i, (s, e) in enumerate(rec["segments"]):
                items.append((f"{stem}_seg{i}", str(root / rec["path"]), int(s), int(e)))
    return [(name, path, s, e, float(weights.get(name, weights.get(name.split("_seg")[0], 1.0))))
            for name, path, s, e in items]


def _scene_to_tmp(scene_xml):
    """render_motion.build_scene_xml 은 원본 옆 임시 파일로 써야 상대 meshdir 이 산다."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=mc.MJCF_PATH.parent, delete=False) as fh:
        fh.write(scene_xml)
    return fh.name


def render_npz(npz_path, out_mp4, width=960, height=640, max_seconds=0.0):
    """NPZ 의 base_link 포즈 + joint_pos(23, 손목 0) 로 FK 렌더 → 관절 순서 매핑 육안 검증."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio.v2 as imageio
    import mujoco
    import render_motion
    d = np.load(npz_path, allow_pickle=False)
    scene = render_motion.build_scene_xml(str(mc.MJCF_PATH), width, height)
    tmp = _scene_to_tmp(scene)                          # 상대 meshdir 유지를 위해 원본 옆 임시 파일
    try:
        m = mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)
    data = mujoco.MjData(m)
    jmap = mc.index_map(mc.mjcf_joint_names(m), mc.POLICY_JOINT_NAMES)
    b = [str(n) for n in d["body_names"]].index(mc.ANCHOR_BODY_NAME)
    fps = float(d["fps"])
    T = d["joint_pos"].shape[0]
    if max_seconds:
        T = min(T, int(max_seconds * fps))
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[0] = 1; opt.geomgroup[1] = 1
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 2.5, 135.0, -12.0
    renderer = mujoco.Renderer(m, height=height, width=width)
    with imageio.get_writer(out_mp4, fps=fps, macro_block_size=1) as w:
        for t in range(T):
            dof = np.zeros(m.nq - 7); dof[jmap] = d["joint_pos"][t]
            data.qpos[:3] = d["body_pos_w"][t, b]; data.qpos[3:7] = d["body_quat_w"][t, b]; data.qpos[7:] = dof
            mujoco.mj_forward(m, data)
            cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.85]
            renderer.update_scene(data, cam, opt)
            w.append_data(renderer.render())
    renderer.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pkls", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--segments", help="qc/segments.jsonl — 경로별 [start,end) 구간")
    ap.add_argument("--segments-root", help="segments 의 path 기준 디렉터리 (기본 retargeting/retargeted)")
    ap.add_argument("--weight", action="append", default=[], help="name=mult (clip 이름 또는 원본 stem)")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="쓰고 나서 검증")
    ap.add_argument("--check-only", help="기존 NPZ 검증만")
    ap.add_argument("--render", help="산출 NPZ 를 FK 렌더한 mp4 경로")
    ap.add_argument("--xml", default=str(mc.MJCF_PATH))
    args = ap.parse_args(argv)
    if args.check_only:
        errs = check_npz(args.check_only)
        print("OK" if not errs else "\n".join(errs))
        return 0 if not errs else 1
    weights = {k: float(v) for k, v in (w.split("=") for w in args.weight)}
    items = iter_inputs(args.pkls, args.segments, args.segments_root, weights)
    if args.max_clips:
        items = items[: args.max_clips]
    if not items or not args.out:
        ap.error("입력 pkl/segments 와 --out 이 필요하다")
    model, data = mc.load_model(args.xml)
    clips, cache = [], {}
    for name, path, s, e, mult in items:
        if path not in cache:
            cache[path] = load_amass_pkl(path)
        rp, rq, dof = resample_clip(cache[path], args.fps, s, e)
        clips.append((name, build_arrays(model, data, rp, rq, dof, args.fps), mult))
    packed = pack_clips(clips, sorted({str(Path(p).resolve()) for _, p, _, _, _ in items}), args.fps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **packed)
    T = int(packed["clip_offsets"][-1])
    print(f"{args.out}: {len(clips)} clip(s), {T} frames @ {args.fps:.0f} Hz ({T / args.fps:.1f}s)")
    rc = 0
    if args.check:
        errs = check_npz(args.out)
        print("check: OK" if not errs else "check FAILED:\n" + "\n".join(errs))
        rc = 0 if not errs else 1
    if args.render:
        render_npz(args.out, args.render)
        print(f"render: {args.render}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
