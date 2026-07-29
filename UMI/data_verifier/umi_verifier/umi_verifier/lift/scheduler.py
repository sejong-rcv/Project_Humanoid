"""head_z(t) → lift(t) 오프라인 스케줄러 (스펙 §5).

1회 시연 → 오프라인 replay 이므로 에피소드 전체를 비인과적으로 본다:
저역필터 → 변화율 히스테리시스 세그먼테이션 → 플래토는 median 으로 완전 고정(전환 구간
밖에서 lift 가 구조적으로 정지 — head 지터 차단), 전환은 rate-limit 단조 램프.
매핑(절대, 2026-07-23 개정 — head cam 을 학습 관측으로 쓰기 위해 사용자 지시): 로봇
head_link2 높이를 사람 head z 와 플래토 단위로 일치시킨다.
  lift = clamp(플래토 median − z_head_base, −0.5, 0)
z_head_base = head 관절 중립·lift=0 에서의 head_link2 원점 높이
            = 1.4316(lift_joint) + 0.102123(head_joint1) + 0.0563797(head_joint2) = 1.5901 m
(rcv_worker.urdf — 전 origin 이 rpy=0 이라 단순 z 합). 사람 head 가 로봇 head 도달범위
[z_head_base−0.5, z_head_base] 밖이면 클램프 + 경고(잔여 높이 불일치는 카메라 시점 오차로
남지만, EE world 궤적은 팔 채널(goals.py)의 z-보정이 항상 정확히 보상한다).
"""
from dataclasses import dataclass, field

import numpy as np

LIFT_LOWER, LIFT_UPPER = -0.5, 0.0   # rcv_worker.urdf lift_joint limit


@dataclass
class Segment:
    kind: str            # "plateau" | "transition"
    i0: int              # 시작 프레임(포함)
    i1: int              # 끝 프레임(미포함)
    lift: float | None = None   # plateau 의 lift 목표 (transition 은 None)


@dataclass
class LiftSchedule:
    lift: np.ndarray     # (N,) 프레임별 lift 목표 (m)
    segments: list       # [Segment]
    h_stand: float       # 기립 기준 head z (최고 플래토 median)
    warnings: list = field(default_factory=list)


def _segment(t, hf, v_on, v_off, hold_n):
    """필터된 head_z 변화율의 히스테리시스 상태기계 → [(kind, i0, i1)]."""
    v = np.gradient(hf, t)
    segs, state, i0, calm = [], "plateau", 0, 0
    for i in range(len(t)):
        if state == "plateau":
            if abs(v[i]) > v_on:
                segs.append(("plateau", i0, i))
                state, i0 = "transition", i
        else:
            calm = calm + 1 if abs(v[i]) < v_off else 0
            if calm >= hold_n:
                j = i - hold_n + 1
                segs.append(("transition", i0, j))
                state, i0, calm = "plateau", j, 0
    segs.append((state, i0, len(t)))
    return [(k, a, b) for k, a, b in segs if b > a]


def _merge_plateaus(segs, hf, min_travel):
    """인접 플래토 median 차 < min_travel 이면 (P,T,P) → P 병합 — 미세 자세 변화 무시."""
    out = list(segs)
    changed = True
    while changed:
        changed = False
        for j in range(len(out) - 2):
            (k1, a1, b1), (k2, _, _), (k3, a3, b3) = out[j], out[j + 1], out[j + 2]
            if k1 == "plateau" and k2 == "transition" and k3 == "plateau":
                if abs(np.median(hf[a3:b3]) - np.median(hf[a1:b1])) < min_travel:
                    out[j:j + 3] = [("plateau", a1, b3)]
                    changed = True
                    break
    return out


def build_lift_schedule(t, head_z, cfg) -> LiftSchedule:
    lc = cfg["lift"]
    z_head_base = float(lc["z_head_base"])
    t = np.asarray(t, dtype=float)
    head_z = np.asarray(head_z, dtype=float)
    n = len(t)
    assert n >= 2 and head_z.shape == (n,)
    warnings = []

    fps = 1.0 / float(np.median(np.diff(t)))
    win = max(1, int(round(float(lc["filter_window_s"]) * fps)))
    pad = np.pad(head_z, (win // 2, win - 1 - win // 2), mode="edge")
    hf = np.convolve(pad, np.ones(win) / win, mode="valid")

    hold_n = max(1, int(round(float(lc["hold_s"]) * fps)))
    segs = _segment(t, hf, float(lc["v_on"]), float(lc["v_off"]), hold_n)
    segs = _merge_plateaus(segs, hf, float(lc["min_travel"]))

    plateaus = [(a, b, float(np.median(hf[a:b]))) for k, a, b in segs if k == "plateau"]
    if not plateaus:
        warnings.append("플래토 미검출(전 구간 전환) — 에피소드 전체 median 1개 플래토로 대체")
        segs = [("plateau", 0, n)]
        plateaus = [(0, n, float(np.median(hf)))]
    h_stand = max(m for _, _, m in plateaus)   # 기립 기준(정보용) — 절대 매핑에는 미사용

    lift = np.full(n, np.nan)
    out_segs = []
    for k, a, b in segs:
        if k == "plateau":
            m = float(np.median(hf[a:b]))
            raw = m - z_head_base   # 절대 매핑: 로봇 head_link2 z == 사람 head z
            val = float(np.clip(raw, LIFT_LOWER, LIFT_UPPER))
            if abs(val - raw) > 1e-12:
                warnings.append(
                    f"플래토 head {m:.3f}m 가 로봇 head 도달범위 "
                    f"[{LIFT_LOWER + z_head_base:.3f}, {LIFT_UPPER + z_head_base:.3f}]m 밖 — "
                    f"잔여 높이 불일치 {abs(val - raw):.3f}m (클램프)")
            lift[a:b] = val
            out_segs.append(Segment("plateau", a, b, val))
        else:
            out_segs.append(Segment("transition", a, b))
    idx = np.arange(n)
    nanm = np.isnan(lift)
    if nanm.any():   # 전환 구간: 인접 플래토 값 사이 선형 램프(에피소드 양끝은 최근접 플래토 유지)
        lift[nanm] = np.interp(idx[nanm], idx[~nanm], lift[~nanm])

    rate_max = float(lc["rate_max"])   # 램프 rate-limit 단조화 — 초과분은 램프가 시간축으로 늘어
    for i in range(1, n):              # 플래토를 침식하고, 그 오차는 팔 보상이 흡수한다(스펙 §5.5)
        dt = t[i] - t[i - 1]
        lo, hi = lift[i - 1] - rate_max * dt, lift[i - 1] + rate_max * dt
        lift[i] = min(max(lift[i], lo), hi)

    return LiftSchedule(lift=lift, segments=out_segs, h_stand=h_stand, warnings=warnings)
