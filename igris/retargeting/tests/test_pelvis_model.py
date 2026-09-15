import numpy as np
import mujoco

import motion_common as mc

OLD = mc.ROOT / "GMR" / "assets" / "robros_igris_c_v2" / "igris_c_v2.xml"


def test_pelvis_model_contracts():
    model, data = mc.load_model()                               # 기본 = pelvis 모델
    joints, bodies = set(mc.mjcf_joint_names(model)), set(mc.mjcf_body_names(model))
    assert model.joint(0).type == mujoco.mjtJoint.mjJNT_FREE and model.body(1).name == "base_link"
    assert set(mc.POLICY_JOINT_NAMES) <= joints and len(joints) == 29          # 정책 23 + 손목 6, 손·목 용접
    assert set(mc.NPZ_BODY_NAMES) <= bodies and mc.ANCHOR_BODY_NAME in bodies
    # 골반이 루트: 엉덩이가 루트 바로 아래, 몸통(Link_Waist_Yaw)은 허리 체인 끝
    hip = model.body("Link_Hip_Pitch_Left"); assert model.body(hip.parentid).name == "base_link"
    torso = model.body("Link_Waist_Yaw"); assert model.body(torso.parentid).name == "Link_Waist_Roll"
    assert model.body(model.body("Link_Shoulder_Pitch_Left").parentid).name == "Link_Waist_Yaw"
    # keyframe: 발이 바닥 근처, 골반이 위
    mujoco.mj_resetDataKeyframe(model, data, 0); mujoco.mj_forward(model, data)
    feet = [data.xpos[model.body(b).id][2] for b in mc.FOOT_BODY_NAMES]
    assert all(0.0 < z < 0.15 for z in feet) and data.qpos[2] > 0.8


def test_limb_frames_match_torso_model():
    """사지 링크의 골반 기준 상대 프레임은 옛 torso 모델과 같아야 한다 (같은 URDF 계보). 허용 1 cm."""
    new, dn = mc.load_model(); old, do = mc.load_model(OLD)
    for m, d in ((new, dn), (old, do)):
        d.qpos[:] = 0; d.qpos[3] = 1; mujoco.mj_forward(m, d)
    def rel(m, d, a, b):
        A, B = m.body(a).id, m.body(b).id
        Ra, Rb = d.xmat[A].reshape(3, 3), d.xmat[B].reshape(3, 3)
        return Ra.T @ Rb, Ra.T @ (d.xpos[B] - d.xpos[A])
    for link in ("Link_Ankle_Roll_Left", "Link_Ankle_Roll_Right", "Link_Wrist_Pitch_Left", "Link_Wrist_Pitch_Right", "Link_Neck_Pitch"):
        Rn, pn = rel(new, dn, "base_link", link); Ro, po = rel(old, do, "Link_Waist_Pitch", link)
        assert np.abs(Rn - Ro).max() < 1e-2 and np.abs(pn - po).max() < 1e-2, link
    # RCV hand 는 옛 더미 손과 같은 위치(0, ±0.0109, −0.024)에 붙지만 방향은 확정 장착 Rx(π)·Rz(±90°) — 영자세에서 손바닥(+x 로컬)이 몸통(∓y), 손가락(+z 로컬)이 아래
    for hand, yb in (("Left_Hand", -1.0), ("Right_Hand", 1.0)):
        Rn, pn = rel(new, dn, "base_link", hand); Ro, po = rel(old, do, "Link_Waist_Pitch", hand)
        assert np.abs(pn - po).max() < 1e-2, hand
        assert np.allclose(Rn @ [1, 0, 0], [0, yb, 0], atol=1e-3) and np.allclose(Rn @ [0, 0, 1], [0, 0, -1], atol=1e-3), hand
