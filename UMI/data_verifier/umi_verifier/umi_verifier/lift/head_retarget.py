"""기록된 사람 head 쿼터니언 → 로봇 head_joint1/2 추종 트랙 (스펙 §5, 옵션 채널).

URDF 체인 순서대로 R ≈ Ry(θ1)·Rz(θ2) 분해(roll 은 로봇에 축이 없어 버림 — 사람 head
roll 은 작음). 저역필터(연속 추종 — head 관절은 가벼워 lift 식 플래토 고정 불필요) →
관절한계 클램프(마진) → 속도 제한. 부호 규약: +Y 회전 = 전방을 아래로(pitch down 양수)
— head_joint1 한계가 +쪽으로 넓은 것([−0.2317, +0.6951])과 정합(내려다보는 동작이 주).
통합 검증(계획 Task 7)에서 실데이터 pitch 부호가 양수(내려다봄)로 나오는지 확인한다.
"""
import numpy as np

# rcv_worker.urdf head_joint1/2 한계
J1_LO, J1_HI = -0.2317, 0.6951   # pitch (axis Y)
J2_LO, J2_HI = -0.35, 0.35       # yaw (axis Z)
LIMIT_MARGIN = 0.02              # rad — 한계 여유


def _quat_to_R(q):  # wxyz → 회전행렬
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _decompose_yz(R):
    """R ≈ Ry(θ1)·Rz(θ2) — 표준 원소 추출(roll=0 일 때 정확, roll 성분 무시).

    Ry(a)·Rz(b) 의 row1 = [sin b, cos b, 0], R[0,2]=sin a·cos? → a = atan2(R02, R22).
    """
    th2 = float(np.arctan2(R[1, 0], R[1, 1]))
    th1 = float(np.arctan2(R[0, 2], R[2, 2]))
    return th1, th2


def build_head_track(t, quats, cfg):
    """t(N,), quats(N,4 wxyz, robot base 좌표계) → (head(N,2), head_qd(N,2), warnings)."""
    hc = cfg["head"]
    t = np.asarray(t, dtype=float)
    n = len(t)
    raw = np.array([_decompose_yz(_quat_to_R(q)) for q in np.asarray(quats, dtype=float)])
    assert raw.shape == (n, 2)

    fps = 1.0 / float(np.median(np.diff(t)))
    win = max(1, int(round(float(hc["filter_window_s"]) * fps)))
    filt = np.empty_like(raw)
    for j in range(2):
        pad = np.pad(raw[:, j], (win // 2, win - 1 - win // 2), mode="edge")
        filt[:, j] = np.convolve(pad, np.ones(win) / win, mode="valid")

    lo = np.array([J1_LO + LIMIT_MARGIN, J2_LO + LIMIT_MARGIN])
    hi = np.array([J1_HI - LIMIT_MARGIN, J2_HI - LIMIT_MARGIN])
    head = np.clip(filt, lo, hi)
    warnings = []
    n_clip = int((head != filt).any(axis=1).sum())
    if n_clip:
        warnings.append(f"head 관절한계 클램프 {n_clip}/{n} 프레임 — 잔여 방향 불일치 존재")

    rate_max = float(hc["rate_max"])
    for i in range(1, n):   # 속도 제한(전진 클램프)
        dt = t[i] - t[i - 1]
        head[i] = np.clip(head[i], head[i - 1] - rate_max * dt,
                          head[i - 1] + rate_max * dt)

    qd = np.zeros_like(head)
    qd[1:] = (head[1:] - head[:-1]) / np.diff(t)[:, None]
    return head, qd, warnings
