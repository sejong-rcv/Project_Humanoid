"""EE goal z-보정 (스펙 §6): goal_z′ = goal_z − (lift(t) − lift_ref).

lift 는 base→arm_base_link 순수 수직(+z) 프리즘이므로, 시변 lift 의 효과는 고정-lift
(lift_ref) IK 모델 기준 goal 의 z 평행이동과 정확히 등가다. 이 보정 덕에 기존 14-DOF
cuRobo 서버·velocity-clamp 트래커·lock_joints 를 무변경 재사용한다.
orientation·xy 불변, 입력 불변(deepcopy).
"""
import copy


def correct_frames(frames, lift, lift_ref):
    """frames[i] 의 left/right pose z 를 lift[i] 로 보정한 새 리스트 반환(원본 불변)."""
    assert len(frames) == len(lift), (len(frames), len(lift))
    out = []
    for fr, lv in zip(frames, lift):
        g = copy.deepcopy(fr)
        dz = float(lv) - float(lift_ref)
        g.left_pose.pos[2] -= dz
        g.right_pose.pos[2] -= dz
        out.append(g)
    return out
