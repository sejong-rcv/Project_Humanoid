"""rcv_worker_traj/v1 로드 + 정적 preflight (ROS 비의존 — 유닛 테스트 가능).

ROS 연결 검사(/joint_states 수신, 액션 서버 응답)는 replay_node.wait_ready 가 담당.
"""
import json
from dataclasses import dataclass

from rcv_worker_replay.limits import (EXPECTED_JOINT_NAMES, LOCKED_LIMITS,
                                      MAX_JOINT_VEL, POSITION_LIMITS)

SCHEMA = "rcv_worker_traj/v1"


@dataclass
class TrajFile:
    episode: str
    verdict: str
    joint_names: list
    locked_joints: dict
    rate_hz: float
    t: list   # [N]
    q: list   # [N][14]
    qd: list  # [N][14]
    home_q: list = None   # rcv_worker_traj/v1 선택 필드(14) — 플레이어 홈 복귀 목표. 구 파일은 None


def load_traj(path):
    with open(path) as f:
        doc = json.load(f)
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"지원하지 않는 스키마: {doc.get('schema')!r} (기대: {SCHEMA})")
    pts = doc["points"]
    n_j = len(doc["joint_names"])
    for i, p in enumerate(pts):
        if len(p["q"]) != n_j or len(p["qd"]) != n_j:
            raise ValueError(f"point {i}: q/qd 길이가 joint_names({n_j})와 다름 "
                             f"(q={len(p['q'])}, qd={len(p['qd'])})")
    return TrajFile(
        episode=doc["episode"], verdict=doc["verdict"],
        joint_names=doc["joint_names"], locked_joints=doc["locked_joints"],
        rate_hz=doc["rate_hz"],
        t=[p["t"] for p in pts], q=[p["q"] for p in pts], qd=[p["qd"] for p in pts],
        home_q=doc.get("home_q"))


def preflight_static(traj, time_scale=1.0, force=False):
    """정적 검사. 오류 문자열 목록 반환(빈 목록 = 통과)."""
    errs = []
    if traj.verdict != "PASS" and not force:
        errs.append(f"verdict={traj.verdict} — PASS 가 아님 (--force 로만 우회)")
    if time_scale < 1.0:
        errs.append(f"time_scale={time_scale} — 1.0 이상(감속 전용)만 허용")
    if traj.joint_names != EXPECTED_JOINT_NAMES:
        errs.append("joint_names 불일치: 앞 7=arm_l_joint1..7, 뒤 7=arm_r_joint1..7 이어야 함")
        return errs  # 이후 인덱스 기반 검사가 무의미
    if not traj.t or not (len(traj.t) == len(traj.q) == len(traj.qd)):
        errs.append("points 비어 있음 또는 t/q/qd 길이 불일치")
        return errs
    for i in range(1, len(traj.t)):
        if traj.t[i] <= traj.t[i - 1]:
            errs.append(f"t 비단조 증가: index {i}")
            break
    for name, (lo, hi) in LOCKED_LIMITS.items():
        v = traj.locked_joints.get(name)
        if v is None or not (lo <= v <= hi):
            errs.append(f"locked_joints[{name}]={v} — 범위 [{lo}, {hi}] 밖이거나 없음")
    for j, name in enumerate(traj.joint_names):
        lo, hi = POSITION_LIMITS[name]
        for i, row in enumerate(traj.q):
            if not (lo <= row[j] <= hi):
                errs.append(f"{name} 위치 한계 초과: point {i} q={row[j]:.4f} 범위 [{lo}, {hi}]")
                break
    # 실기 실행 속도 = 원본 속도 / time_scale ≤ MAX_JOINT_VEL
    # ⇔ 원본 속도 ≤ MAX_JOINT_VEL * time_scale
    vmax_raw = MAX_JOINT_VEL * time_scale
    for j, name in enumerate(traj.joint_names):
        for i in range(1, len(traj.t)):
            dt = traj.t[i] - traj.t[i - 1]
            if dt <= 0:
                break
            v = abs(traj.q[i][j] - traj.q[i - 1][j]) / dt
            if v > vmax_raw + 1e-9:
                errs.append(f"{name} 속도 한계 초과: point {i} 원본 {v:.3f} rad/s "
                            f"> 허용 {vmax_raw:.3f} (실행 상한 {MAX_JOINT_VEL} × time_scale)")
                break
    # 파일의 qd 는 builders 가 ÷time_scale 후 JTC 스플라인 접선으로 그대로 전달됨
    # → |qd| ≤ MAX_JOINT_VEL * time_scale 경계 검사 (rad↔deg 오염 등 방어)
    for j, name in enumerate(traj.joint_names):
        for i in range(len(traj.t)):
            v = abs(traj.qd[i][j])
            if v > vmax_raw + 1e-9:
                errs.append(f"qd 한계 초과: {name} point {i} |qd|={v:.3f} "
                            f"> {MAX_JOINT_VEL}×time_scale={vmax_raw:.3f} rad/s")
                break
    return errs
