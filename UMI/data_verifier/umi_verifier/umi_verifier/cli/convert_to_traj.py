"""UMI EE 궤적 → q14 joint trajectory JSON 변환만 (검증·재생 없음).

LeRobotDatasetSource 로 EE pose 를 읽어 cuRobo IK 서버(홈 warm-start)로 q14 를 풀고,
에피소드별 rcv_worker_traj/v1 JSON 으로 저장한다. Tier 검증/물리 재생을 하지 않으므로
verdict 는 "UNVERIFIED" 로 남긴다(플레이어/실기 replay 와 스키마 호환).

Isaac 불필요 — cuRobo 서버(ik.zmq_addr)만 떠 있으면 된다. 단 LeRobotDatasetSource 가
pyarrow 를 쓰므로 `~/isaacsim/python.sh` 로 실행(시스템 python3 에는 pyarrow 없음).

  ~/isaacsim/python.sh -m umi_verifier.cli.convert_to_traj \\
      --dataset <변환 데이터셋 루트> --out <디렉토리> [--config <yaml>] [--retarget]
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _points(times, iks):
    """export.py 와 동일한 qd 정의(qd_i=(q_i-q_{i-1})/dt, qd_0=0)로 points 생성."""
    points, prev_t, prev_q = [], None, None
    for t, r in zip(times, iks):
        q = np.asarray(r.q, dtype=float)
        assert q.shape == (14,), f"q shape {q.shape} != (14,)"
        if prev_t is None or t <= prev_t:
            qd = np.zeros(14)
        else:
            qd = (q - prev_q) / (t - prev_t)
        points.append({"t": float(t), "q": q.tolist(), "qd": qd.tolist(),
                       "ik_success": bool(r.success),
                       "ik_pos_err": float(r.pos_err), "ik_rot_err": float(r.rot_err)})
        prev_t, prev_q = t, q
    return points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--retarget", action="store_true",
                    help="config 의 retarget.hand_gap_delta_m 를 적용(기본: 원본 EE 그대로)")
    args = ap.parse_args()

    from umi_verifier.config import load_config
    from umi_verifier.ik.client import ZmqIKClient
    from umi_verifier.sources.lerobot_source import LeRobotDatasetSource
    from umi_verifier.types import JOINT_ORDER

    cfg = load_config(args.config)
    ia = cfg["scene"].get("initial_arm_joints")
    home_q = ([float(x) for x in (list(ia["left"]) + list(ia["right"]))] if ia else None)
    delta = cfg.get("retarget", {}).get("hand_gap_delta_m", 0.0) if args.retarget else 0.0

    source = LeRobotDatasetSource(args.dataset, cfg)
    cli = ZmqIKClient(cfg)
    cli.ping_or_raise()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for meta in source.episodes():
        eid = meta.episode_id
        frames = list(source.frames(eid))
        if delta:
            from umi_verifier.retarget import retarget_hand_gap
            frames, n_skip = retarget_hand_gap(frames, delta)
            if n_skip:
                print(f"[retarget] {eid}: {n_skip} frames skipped", flush=True)
        cli.reset()
        iks = cli.solve_batch(frames)
        ik_ok = sum(1 for r in iks if r.success)
        doc = {
            "schema": "rcv_worker_traj/v1",
            "episode": eid,
            "verdict": "UNVERIFIED",   # 검증/재생 없이 IK 변환만 — 스키마 호환용
            "created": datetime.now(timezone.utc).astimezone().isoformat(),
            "joint_names": list(JOINT_ORDER),
            "locked_joints": {
                "lift_joint": float(cfg["scene"]["lift_position"]),
                "head_joint1": 0.0, "head_joint2": 0.0,
            },
            "rate_hz": float(meta.fps),
            "home_q": home_q,
            "retarget_hand_gap_m": float(delta),
            "points": _points([f.t for f in frames], iks),
        }
        p = out / f"{eid}.traj.json"
        p.write_text(json.dumps(doc))
        written.append(p)
        print(f"[traj] {eid}: {len(frames)}f, IK success {ik_ok}/{len(frames)} → {p}", flush=True)
    cli.close()
    print(f"[done] {len(written)} 에피소드 → {out}", flush=True)


if __name__ == "__main__":
    main()
