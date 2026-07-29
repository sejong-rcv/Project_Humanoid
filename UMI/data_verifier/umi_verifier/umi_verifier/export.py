"""PASS 에피소드의 q14 궤적을 실기 재생용 JSON(rcv_worker_traj/v1)으로 내보낸다.

qd 는 replay 의 velocity feed-forward 와 동일한 정의: qd_i = (q_i - q_{i-1}) / (t_i - t_{i-1}),
qd_0 = 0 (정지 출발). ROS 비의존 — json/numpy 만 사용(모듈 원칙).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from umi_verifier.types import JOINT_ORDER

SCHEMA = "rcv_worker_traj/v1"


def export_episode(out_dir, episode_id, verdict, times, iks, cfg, fps):
    """verdict.passed 이고 iks 가 있을 때만 쓴다(기본). `report.export_unverified: true`
    면 FAIL 에피소드도 내보낸다(2026-07-10 사용자 요청 — 실기 시험용). 이때 verdict
    필드에 실패 코드를 그대로 남겨 실기 쪽에서 미검증본을 식별할 수 있게 한다.
    반환: 파일 경로 또는 None."""
    if iks is None:
        return None
    if not verdict.passed and not cfg.get("report", {}).get("export_unverified", False):
        return None
    points, prev_t, prev_q = [], None, None
    for t, r in zip(times, iks):
        q = np.asarray(r.q, dtype=float)
        assert q.shape == (14,), f"q shape {q.shape} != (14,)"
        if prev_t is None or t <= prev_t:
            qd = np.zeros(14)
        else:
            qd = (q - prev_q) / (t - prev_t)
        points.append({"t": float(t), "q": q.tolist(), "qd": qd.tolist()})
        prev_t, prev_q = t, q
    doc = {
        "schema": SCHEMA,
        "episode": episode_id,
        "verdict": "PASS" if verdict.passed else "FAIL:" + ",".join(verdict.fail_codes),
        "created": datetime.now(timezone.utc).astimezone().isoformat(),
        "joint_names": list(JOINT_ORDER),
        "locked_joints": {
            "lift_joint": float(cfg["scene"]["lift_position"]),
            "head_joint1": 0.0,
            "head_joint2": 0.0,
        },
        "rate_hz": float(fps),
        # 플레이어 홈 복귀의 단일 출처(scene.initial_arm_joints). 구 config 면 null.
        "home_q": ([float(x) for x in (list(ia["left"]) + list(ia["right"]))]
                   if (ia := cfg["scene"].get("initial_arm_joints")) else None),
        # 이 궤적에 적용된 손간격 리타겟(이력 추적 — 플레이어 박스 carry 판정도 이 값 재적용)
        "retarget_hand_gap_m": float(cfg.get("retarget", {}).get("hand_gap_delta_m", 0.0)),
        "points": points,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{episode_id}.traj.json"
    p.write_text(json.dumps(doc))
    return p
