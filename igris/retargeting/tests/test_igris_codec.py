import json
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

import motion_common as mc
import igris_codec as ic


def _phi_identity(tmp_path):
    joints = []
    for ig, g1 in ic.G1_OF.items():
        a = -1.0 if "Elbow" in ig else 1.0
        joints.append({"igris": ig, "g1": g1, "a": a, "b": 0.0, "r2": 1.0})
    phi = {"format": "igris-phi/1", "joints": joints, "waist": {"mode": "closed_form"},
           "root": {"s_xy": 1.1, "z_a": 1.127, "z_b": 0.0}, "intent": {"v_scale": 1 / 1.1},
           "wrists": "keyframe_default"}
    p = tmp_path / "phi.json"
    p.write_text(json.dumps(phi))
    return p


def test_waist_closed_form_roundtrip():
    rng = np.random.default_rng(0)
    wy, wr, wp = (rng.uniform(-0.3, 0.3, 50) for _ in range(3))
    p, r, y = ic.waist_g1_to_igris(wy, wr, wp)
    Rg = R.from_euler("ZXY", np.stack([wy, wr, wp], -1)).as_matrix()
    Ri = R.from_euler("YXZ", np.stack([-p, -r, -y], -1)).as_matrix()
    assert np.abs(Rg - Ri).max() < 1e-9
    # 소각에서 부호 반전 근사 (오차는 2차항 ~amp^2 이라 ±0.3 rad 에서는 0.09 까지 벌어진다)
    wy, wr, wp = (rng.uniform(-0.1, 0.1, 50) for _ in range(3))
    p, r, y = ic.waist_g1_to_igris(wy, wr, wp)
    assert np.allclose(p, -wp, atol=0.05) and np.allclose(r, -wr, atol=0.05) and np.allclose(y, -wy, atol=0.05)


def test_decoder_and_payload(tmp_path):
    phi = ic.PhiDecoder(_phi_identity(tmp_path))
    q = np.zeros((3, 36)); q[:, 2] = ic.G1_DEFAULT_HEIGHT; q[:, 3] = 1.0; q[:, 7:] = ic.G1_DEFAULT29
    q[1, 0] = 0.5                                  # 1 프레임 전진
    root_pos, root_quat, joints = phi.decode(q)
    assert abs(root_pos[1, 0] - 0.55) < 1e-9 and abs(root_pos[0, 2] - 1.127 * ic.G1_DEFAULT_HEIGHT) < 1e-9
    assert set(joints) == set(mc.POLICY_JOINT_NAMES)
    assert abs(joints["Joint_Knee_Pitch_Left"][0] - 0.3) < 1e-9 and abs(joints["Joint_Elbow_Pitch_Left"][0]) < 1e-9

    pb = ic.PayloadBuilder()
    payload, dof31, qpos = pb.frame(root_pos[0], root_quat[0], {k: v[0] for k, v in joints.items()})
    assert payload["link_body_list"] == list(ic.KEYBODY14) and len(payload["dof_pos"][0]) == 31
    kb = np.asarray(payload["keybody_pos_local"][0]).reshape(14, 3)
    assert np.abs(kb[0]).max() < 1e-9                     # base_link(=Link_Waist_Yaw) 는 앵커 자신
    # 앵커 = Link_Waist_Yaw 월드 포즈 (FK 로 직접 확인)
    model, data = mc.load_model()
    data.qpos[:] = qpos; mujoco.mj_kinematics(model, data)
    tid = model.body(ic.ANCHOR).id
    assert np.allclose(payload["root_pos"][0], data.xpos[tid]) and np.allclose(payload["root_rot"][0], data.xquat[tid])
    # 손목 = keyframe 기본, 목 = 0
    _, _, key = mc.keyframe_pose(model)
    names = mc.mjcf_joint_names(model)
    assert dof31[ic.SDK31.index("Joint_Wrist_Roll_Left")] == key[names.index("Joint_Wrist_Roll_Left")]
    assert dof31[ic.SDK31.index("Joint_Neck_Yaw")] == 0.0
    # 두 번째 프레임에서 속도 유한차분
    payload2, _, _ = pb.frame(root_pos[1], root_quat[1], {k: v[1] for k, v in joints.items()})
    assert abs(payload2["root_vel"][0][0] - 0.55 * 50.0) < 1e-6


def test_shoulder_closed_form_matches_g1_frames():
    """G1: Rx(±θ)·Ry(p)·Rx(∓θ)·Rx(r)·Rz(y) == IGRIS: Ry(p')·Rx(r')·Rz(y')"""
    rng = np.random.default_rng(1)
    p, r, y = (rng.uniform(-0.8, 0.8, 40) for _ in range(3))
    for side, s in (("Left", 1.0), ("Right", -1.0)):
        pp, rr, yy = ic.shoulder_g1_to_igris(p, r, y, side)
        t = s * ic.G1_SHOULDER_TILT
        Rg = (R.from_euler("x", np.full(40, t)) * R.from_euler("y", p) * R.from_euler("x", r - t) * R.from_euler("z", y)).as_matrix()
        Ri = R.from_euler("YXZ", np.stack([pp, rr, yy], -1)).as_matrix()
        assert np.abs(Rg - Ri).max() < 1e-9


def test_decoder_v2_post_affine(tmp_path):
    joints = [{"igris": ig, "g1": g1, "a": 1.0, "b": 0.0, "r2": 1.0} for ig, g1 in ic.G1_OF.items()]
    post_w = [{"igris": n, "a": 1.0, "b": 0.163 if n == "Joint_Waist_Pitch" else 0.0, "r2": 1.0} for n in ic.WAIST]
    post_s = {side: [{"igris": n, "a": 1.0, "b": 0.0, "r2": 1.0} for n in ic.GROUPS[f"shoulder_{side}"]] for side in ("Left", "Right")}
    phi = {"format": "igris-phi/2", "joints": joints,
           "closed_form": {"waist": {"post": post_w}, "shoulder_Left": {"post": post_s["Left"]}, "shoulder_Right": {"post": post_s["Right"]}},
           "root": {"s_xy": 1.0, "z_a": 1.0, "z_b": 0.0}, "intent": {"v_scale": 1.0}, "wrists": "keyframe_default"}
    pth = tmp_path / "phi2.json"; pth.write_text(json.dumps(phi))
    dec = ic.PhiDecoder(pth)
    q = np.zeros((1, 29)); q[0, ic.G1_IDX["waist_pitch_joint"]] = 0.2
    q[0, ic.G1_IDX["left_shoulder_pitch_joint"]] = -0.3; q[0, ic.G1_IDX["left_shoulder_roll_joint"]] = 0.5
    out = dec.joints(q)
    assert set(out) == set(mc.POLICY_JOINT_NAMES)
    assert abs(out["Joint_Waist_Pitch"][0] - (-0.2 + 0.163)) < 1e-9          # 닫힌형(−0.2) + 사후 오프셋
    pp, rr, yy = ic.shoulder_g1_to_igris(np.array([-0.3]), np.array([0.5]), np.zeros(1), "Left")
    assert abs(out["Joint_Shoulder_Roll_Left"][0] - rr[0]) < 1e-9 and abs(out["Joint_Shoulder_Pitch_Left"][0] - pp[0]) < 1e-9
    assert abs(out["Joint_Shoulder_Yaw_Left"][0] - yy[0]) < 1e-9 and abs(yy[0]) > 1e-6   # 기울기 탓에 원시 아핀(=0)과 다르다


def test_shoulder_unfold_keeps_branch():
    """roll > 90° 에서 as_euler 가 pitch·yaw 를 ±π 로 접는다 → 등가 분기로 되편 값이 관절 범위 안에 남아야 한다."""
    pp, rr, yy = ic.shoulder_g1_to_igris(0.0, 2.0, 0.0, "Left")
    assert abs(pp[0]) < 1e-9 and abs(rr[0] - 2.0) < 1e-9 and abs(yy[0]) < 1e-9
    rng = np.random.default_rng(3)
    p, y = (rng.uniform(-0.8, 0.8, 60) for _ in range(2))
    r = rng.uniform(1.0, 2.5, 60)
    for side, s in (("Left", 1.0), ("Right", -1.0)):
        a, b, c = ic.shoulder_g1_to_igris(p, r, y, side)
        t = s * ic.G1_SHOULDER_TILT
        Rg = (R.from_euler("x", np.full(60, t)) * R.from_euler("y", p) * R.from_euler("x", r - t) * R.from_euler("z", y)).as_matrix()
        assert np.abs(Rg - R.from_euler("YXZ", np.stack([a, b, c], -1)).as_matrix()).max() < 1e-9
        assert not ((np.abs(a) > np.pi / 2) & (np.abs(c) > np.pi / 2)).any()      # 접힌 프레임이 남지 않는다
