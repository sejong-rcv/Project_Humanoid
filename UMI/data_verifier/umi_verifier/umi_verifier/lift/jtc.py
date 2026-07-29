"""실기 JTC(joint_trajectory_controller) 수학 재현 — 순수 numpy (스펙 §4).

실기 컨트롤러는 위치+속도 웨이포인트를 받으면 구간별 cubic Hermite 로 보간해
update_rate(100Hz)로 위치 명령을 뽑는다. 이 모듈은 그 보간·setup quintic·tolerance
판정을 ROS 없이 동일한 수학으로 재현한다 — 미러 실행기(replay_player_mirror)의 심장.
time_scale 은 트랙 생성 전에 t×scale, qd/scale 로 반영한다(실기 빌더와 동일 정의).
"""
from dataclasses import dataclass

import numpy as np


class CubicTrack:
    """위치+속도 웨이포인트의 구간별 cubic Hermite 보간 (JTC 와 동일).

    t: (N,) 단조 증가, q/qd: (N, D). sample 은 범위 밖에서 양끝값 유지(속도 0).
    """

    def __init__(self, t, q, qd):
        self.t = np.asarray(t, dtype=float)
        self.q = np.atleast_2d(np.asarray(q, dtype=float))
        self.qd = np.atleast_2d(np.asarray(qd, dtype=float))
        if self.t.ndim != 1 or len(self.t) < 2:
            raise ValueError("웨이포인트 2개 이상 필요")
        if not (self.q.shape == self.qd.shape and self.q.shape[0] == len(self.t)):
            raise ValueError(f"모양 불일치: t{self.t.shape} q{self.q.shape} qd{self.qd.shape}")
        if not (np.diff(self.t) > 0).all():
            raise ValueError("t 는 단조 증가여야 함")

    def sample(self, tq):
        """tq(초, 스칼라) → (q(D,), qd(D,))."""
        t, q, qd = self.t, self.q, self.qd
        if tq <= t[0]:
            return q[0].copy(), np.zeros_like(q[0])
        if tq >= t[-1]:
            return q[-1].copy(), np.zeros_like(q[-1])
        i = int(np.searchsorted(t, tq, side="right") - 1)
        h = t[i + 1] - t[i]
        s = (tq - t[i]) / h
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        pos = h00 * q[i] + h10 * h * qd[i] + h01 * q[i + 1] + h11 * h * qd[i + 1]
        d00 = (6 * s**2 - 6 * s) / h
        d10 = 3 * s**2 - 4 * s + 1
        d01 = (-6 * s**2 + 6 * s) / h
        d11 = 3 * s**2 - 2 * s
        vel = d00 * q[i] + d10 * qd[i] + d01 * q[i + 1] + d11 * qd[i + 1]
        return pos, vel


def quintic_profile(q0, q1, duration_s, rate_hz):
    """실기 build_setup_trajectory 와 동일한 quintic(양끝 속도·가속 0)의 rate_hz 샘플.

    반환: (t(M,), q(M,D), qd(M,D)) — t[0]=0, t[-1]=duration_s, M=duration×rate+1.
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    n = max(2, int(round(duration_s * rate_hz)) + 1)
    t = np.linspace(0.0, duration_s, n)
    tau = t / duration_s
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    sd = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / duration_s
    q = q0[None, :] + (q1 - q0)[None, :] * s[:, None]
    qd = (q1 - q0)[None, :] * sd[:, None]
    return t, q, qd


@dataclass
class ToleranceChecker:
    """실기 JTC tolerance 판정 재현 — 관절별 |명령−실측| 절대 오차 (스펙 §4).

    check_path: 실행 중 오차 > path_tol 인 관절명 리스트(비면 통과) = abort 사유.
    check_goal: 종료 명령 대비 오차 > goal_tol 인 관절명 리스트. goal_time_s 는
    호출측(미러 루프)이 settle 시간창으로 사용한다.
    """
    names: list
    path_tol: np.ndarray
    goal_tol: np.ndarray
    goal_time_s: float = 1.0

    def check_path(self, cmd, meas):
        err = np.abs(np.asarray(meas, dtype=float) - np.asarray(cmd, dtype=float))
        return [self.names[j] for j in np.nonzero(err > self.path_tol)[0]]

    def check_goal(self, cmd_final, meas):
        err = np.abs(np.asarray(meas, dtype=float) - np.asarray(cmd_final, dtype=float))
        return [self.names[j] for j in np.nonzero(err > self.goal_tol)[0]]
