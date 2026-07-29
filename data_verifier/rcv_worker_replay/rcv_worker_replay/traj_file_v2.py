"""rcv_worker_traj/v2 로드 + 정적 preflight (add-on — traj_file.py 무수정, ROS 비의존).

v2 = v1 + points[].lift/lift_qd + 최상위 "lift":{"joint","ref",...}; locked_joints 는 head 만.
v1 검사 재사용을 위해 팔 뷰(TrajFile)의 locked_joints 에 lift_ref 를 채워 넣는다 —
preflight 의 lift_joint 범위 검사가 그대로 ref 검증이 된다. setup 의 lift 목표는 ref 가
아니라 points[0].lift 다(replay_node_lift 참조).
"""
import json
from dataclasses import dataclass

from rcv_worker_replay.limits import LOCKED_LIMITS
from rcv_worker_replay.traj_file import TrajFile, preflight_static

SCHEMA = "rcv_worker_traj/v2"
LIFT_MAX_VEL = 0.5   # m/s — umi_lift.yaml lift.rate_max 와 동일(커플링)
HEAD_MAX_VEL = 1.0   # rad/s — umi_lift.yaml head.rate_max 와 동일(커플링)


@dataclass
class TrajV2File:
    v1: TrajFile        # 팔 뷰 — builders.build_arm_goal / report.tracking_errors 에 그대로 전달
    lift: list          # [N] m
    lift_qd: list       # [N] m/s
    lift_ref: float
    head: list | None = None      # [N][2] rad — 옵션 head 추종 트랙
    head_qd: list | None = None   # [N][2] rad/s

    @property
    def episode(self):
        return self.v1.episode

    @property
    def t(self):
        return self.v1.t


def load_traj_v2(path):
    with open(path) as f:
        doc = json.load(f)
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"지원하지 않는 스키마: {doc.get('schema')!r} (기대: {SCHEMA})")
    pts = doc["points"]
    n_j = len(doc["joint_names"])
    has_head = "head" in pts[0]
    for i, p in enumerate(pts):
        if len(p["q"]) != n_j or len(p["qd"]) != n_j:
            raise ValueError(f"point {i}: q/qd 길이가 joint_names({n_j})와 다름")
        if "lift" not in p or "lift_qd" not in p:
            raise ValueError(f"point {i}: lift/lift_qd 없음 — v2 아님")
        if has_head != ("head" in p) or has_head != ("head_qd" in p):
            raise ValueError(f"point {i}: head/head_qd 존재가 프레임 간 불일치")
        if has_head and (len(p["head"]) != 2 or len(p["head_qd"]) != 2):
            raise ValueError(f"point {i}: head 는 [θ1,θ2] 2개여야 함")
    lift_ref = float(doc["lift"]["ref"])
    v1 = TrajFile(
        episode=doc["episode"], verdict=doc["verdict"],
        joint_names=doc["joint_names"],
        locked_joints={**doc["locked_joints"], "lift_joint": lift_ref},
        rate_hz=doc["rate_hz"],
        t=[p["t"] for p in pts], q=[p["q"] for p in pts], qd=[p["qd"] for p in pts],
        home_q=doc.get("home_q"))
    return TrajV2File(v1=v1, lift=[float(p["lift"]) for p in pts],
                      lift_qd=[float(p["lift_qd"]) for p in pts], lift_ref=lift_ref,
                      head=[[float(x) for x in p["head"]] for p in pts] if has_head else None,
                      head_qd=[[float(x) for x in p["head_qd"]] for p in pts] if has_head else None)


def preflight_static_v2(traj2, time_scale=1.0, force=False):
    """v1 정적 검사(팔 뷰) + lift 트랙 검사. 오류 문자열 목록 반환(빈 목록 = 통과)."""
    errs = preflight_static(traj2.v1, time_scale, force)
    lo, hi = LOCKED_LIMITS["lift_joint"]
    t = traj2.v1.t
    if len(traj2.lift) != len(t):
        errs.append(f"lift 길이({len(traj2.lift)}) != points({len(t)})")
        return errs
    for i, v in enumerate(traj2.lift):
        if not (lo <= v <= hi):
            errs.append(f"lift 위치 한계 초과: point {i} {v:.4f} 범위 [{lo}, {hi}]")
            break
    vmax = LIFT_MAX_VEL * time_scale
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if dt <= 0:
            break
        v = abs(traj2.lift[i] - traj2.lift[i - 1]) / dt
        if v > vmax + 1e-9:
            errs.append(f"lift 속도 한계 초과: point {i} {v:.3f} m/s > {vmax:.3f}")
            break
    for i, v in enumerate(traj2.lift_qd):
        if abs(v) > vmax + 1e-9:
            errs.append(f"lift_qd 한계 초과: point {i} |{v:.3f}| > {vmax:.3f}")
            break
    if traj2.head is not None:
        limits = [LOCKED_LIMITS["head_joint1"], LOCKED_LIMITS["head_joint2"]]
        for j in range(2):
            lo_h, hi_h = limits[j]
            for i, h in enumerate(traj2.head):
                if not (lo_h <= h[j] <= hi_h):
                    errs.append(f"head 위치 한계 초과: joint{j+1} point {i} "
                                f"{h[j]:.4f} 범위 [{lo_h}, {hi_h}]")
                    break
        vmax_h = HEAD_MAX_VEL * time_scale
        for i in range(1, len(t)):
            dth = t[i] - t[i - 1]
            if dth <= 0:
                break
            v = max(abs(traj2.head[i][j] - traj2.head[i - 1][j]) / dth for j in range(2))
            if v > vmax_h + 1e-9:
                errs.append(f"head 속도 한계 초과: point {i} {v:.3f} rad/s > {vmax_h:.3f}")
                break
        for i, hqd in enumerate(traj2.head_qd):
            v = max(abs(hqd[0]), abs(hqd[1]))
            if v > vmax_h + 1e-9:
                errs.append(f"head_qd 한계 초과: point {i} |{v:.3f}| > {vmax_h:.3f}")
                break
    return errs
