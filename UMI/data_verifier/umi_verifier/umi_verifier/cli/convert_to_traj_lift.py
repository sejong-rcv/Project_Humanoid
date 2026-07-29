"""UMI EE+head 궤적 → lift 스케줄 + q14 → rcv_worker_traj/v2 JSON 변환 (add-on).

convert_to_traj 의 lift 확장(기존 파일 무수정): LeRobotHeadSource 로 head 까지 읽고
head_z → lift(t) 스케줄(lift/scheduler) → EE goal z-보정(lift/goals) → 기존 cuRobo IK
서버(무변경, lock lift=lift_ref)로 q14 → points[].lift/lift_qd 포함 v2 저장.

Isaac 불필요 — cuRobo 서버(ik.zmq_addr)만 떠 있으면 된다. pyarrow 필요 → isaac python 실행.

  ~/isaacsim/python.sh -m umi_verifier.cli.convert_to_traj_lift \\
      --dataset <head packed 데이터셋 루트> --out <디렉토리> [--config config/umi_lift.yaml]
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "umi_lift.yaml"
SCHEMA = "rcv_worker_traj/v2"


def _points_v2(times, iks, lift, head=None, head_qd=None):
    """v1 _points 와 동일한 전진차분 qd 정의 + lift/lift_qd (+옵션 head/head_qd)."""
    points, prev_t, prev_q, prev_l = [], None, None, None
    for i, (t, r, lv) in enumerate(zip(times, iks, lift)):
        q = np.asarray(r.q, dtype=float)
        assert q.shape == (14,), f"q shape {q.shape} != (14,)"
        lv = float(lv)
        if prev_t is None or t <= prev_t:
            qd, ld = np.zeros(14), 0.0
        else:
            qd = (q - prev_q) / (t - prev_t)
            ld = (lv - prev_l) / (t - prev_t)
        p = {"t": float(t), "q": q.tolist(), "qd": qd.tolist(),
             "lift": lv, "lift_qd": float(ld),
             "ik_success": bool(r.success),
             "ik_pos_err": float(r.pos_err), "ik_rot_err": float(r.rot_err)}
        if head is not None:
            p["head"] = [float(x) for x in head[i]]
            p["head_qd"] = [float(x) for x in head_qd[i]]
        points.append(p)
        prev_t, prev_q, prev_l = t, q, lv
    return points


def build_v2_doc(eid, fps, home_q, lift_ref, z_head_base, times, iks, schedule,
                 head=None, head_qd=None, head_meta=None):
    from umi_verifier.types import JOINT_ORDER
    doc = {
        "schema": SCHEMA,
        "episode": eid,
        "verdict": "UNVERIFIED",   # 변환만 — 플레이어/실기 스키마 계약 유지
        "created": datetime.now(timezone.utc).astimezone().isoformat(),
        "joint_names": list(JOINT_ORDER),
        # lift 는 트랙(§8). head 0,0 은 head 트랙 부재/미지원 소비자용 폴백 —
        # 트랙이 있으면 소비자(실기 노드·미러)는 points[].head 를 우선한다.
        "locked_joints": {"head_joint1": 0.0, "head_joint2": 0.0},
        "lift": {"joint": "lift_joint", "ref": float(lift_ref),
                 "z_head_base": float(z_head_base),   # 절대 매핑 기준(재현성 기록)
                 "h_stand": float(schedule.h_stand),
                 "warnings": list(schedule.warnings)},
        "rate_hz": float(fps),
        "home_q": home_q,
        "retarget_hand_gap_m": 0.0,
        "points": _points_v2(times, iks, schedule.lift, head, head_qd),
    }
    if head_meta is not None:
        doc["head"] = head_meta
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--head-track", action="store_true",
                    help="head pitch/yaw 추종 트랙 포함 (기본: z만 — head 잠금)")
    args = ap.parse_args()

    from umi_verifier.config import load_config
    from umi_verifier.ik.client import ZmqIKClient
    from umi_verifier.lift.goals import correct_frames
    from umi_verifier.lift.scheduler import build_lift_schedule
    from umi_verifier.lift.source import LeRobotHeadSource

    cfg = load_config(args.config)
    lift_ref = float(cfg["lift"]["lift_ref"])
    # 커플링(스펙 §6): scene.lift_position(sim/hold) == lift.lift_ref == cuRobo lock_joints.lift_joint
    if lift_ref != float(cfg["scene"]["lift_position"]):
        raise SystemExit(f"config 커플링 위반: lift.lift_ref({lift_ref}) != "
                         f"scene.lift_position({cfg['scene']['lift_position']})")
    ia = cfg["scene"].get("initial_arm_joints")
    home_q = ([float(x) for x in (list(ia["left"]) + list(ia["right"]))] if ia else None)

    source = LeRobotHeadSource(args.dataset, cfg)
    cli = ZmqIKClient(cfg)
    cli.ping_or_raise()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for meta in source.episodes():
        eid = meta.episode_id
        frames = list(source.frames(eid))
        sched = build_lift_schedule([f.t for f in frames],
                                    [f.head_pose.pos[2] for f in frames], cfg)
        for w in sched.warnings:
            print(f"[lift] {eid}: 경고 — {w}", flush=True)
        for g in sched.segments:
            tag = f"lift={g.lift:+.3f}" if g.kind == "plateau" else "ramp"
            print(f"[lift] {eid}: {g.kind} f[{g.i0}:{g.i1}] {tag}", flush=True)
        head = head_qd = head_meta = None
        if args.head_track:
            from umi_verifier.lift.head_retarget import build_head_track
            head, head_qd, hw = build_head_track(
                [f.t for f in frames], [f.head_pose.quat for f in frames], cfg)
            for w in hw:
                print(f"[head] {eid}: 경고 — {w}", flush=True)
            print(f"[head] {eid}: pitch [{head[:, 0].min():+.3f},{head[:, 0].max():+.3f}] "
                  f"yaw [{head[:, 1].min():+.3f},{head[:, 1].max():+.3f}]", flush=True)
            head_meta = {"joints": ["head_joint1", "head_joint2"], "warnings": list(hw)}
        goals = correct_frames(frames, sched.lift, lift_ref)
        cli.reset()
        iks = cli.solve_batch(goals)
        ik_ok = sum(1 for r in iks if r.success)
        doc = build_v2_doc(eid, meta.fps, home_q, lift_ref,
                           float(cfg["lift"]["z_head_base"]),
                           [f.t for f in frames], iks, sched,
                           head=head, head_qd=head_qd, head_meta=head_meta)
        p = out / f"{eid}.traj.json"
        p.write_text(json.dumps(doc))
        written.append(p)
        print(f"[traj] {eid}: {len(frames)}f, IK {ik_ok}/{len(frames)}, "
              f"lift [{sched.lift.min():+.3f},{sched.lift.max():+.3f}] → {p}", flush=True)
    cli.close()
    print(f"[done] {len(written)} 에피소드 → {out}", flush=True)


if __name__ == "__main__":
    main()
