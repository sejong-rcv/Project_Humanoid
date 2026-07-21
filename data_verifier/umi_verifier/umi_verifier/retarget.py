"""손간격 리타겟(embodiment 보정) — 순수 함수, ROS/Isaac 비의존.

실기 UMI 그리퍼 TCP→접촉면 +9.3mm/측 vs rcv_worker palm −1.9mm/측 = 11.1mm/측 차이
(2026-07-10 분석). delta_m(총 간격 변화, 음수=좁힘)를 손간 축 단위벡터를 따라 좌/우
EE 위치에 반씩 나눠 적용한다. 자세(quat)·grip·중점은 불변.
"""
import numpy as np


def retarget_hand_gap(frames, delta_m):
    """frames 의 좌/우 EE 위치를 in-place 보정. 반환: (frames, 스킵 프레임 수).

    손간거리 <= |delta_m| 인 퇴화 프레임은 무보정 통과(스킵 카운트) — 보정하면
    간격이 0 이하로 뒤집힌다. delta_m == 0 이면 전체 no-op.
    """
    if not delta_m:
        return frames, 0
    skipped = 0
    half = float(delta_m) / 2.0
    for f in frames:
        sep = f.right_pose.pos - f.left_pose.pos
        d = float(np.linalg.norm(sep))
        if d <= abs(delta_m):
            skipped += 1
            continue
        u = sep / d
        f.left_pose.pos = f.left_pose.pos - u * half
        f.right_pose.pos = f.right_pose.pos + u * half
    return frames, skipped
