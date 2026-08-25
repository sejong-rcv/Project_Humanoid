import numpy as np
import pytest
import torch

from igris_c_wbt.assets.igris_c import STUDENT_JOINT_NAMES, TRACK_BODY_NAMES
from igris_c_wbt.motion.npz_motion import MultiClipMotion

NPZ = "/home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/box_pickup_clean.npz"
NPZ20 = "/home/rcv/workspace/Project_Humanoid/igris/retargeting/npz/amass_qc20.npz"


def robot_names():
    d = np.load(NPZ, allow_pickle=False)
    joints = [str(x) for x in d["joint_names"]][::-1] + ["Joint_Wrist_Yaw_Left", "l_0_joint_thumb_proximal"]   # 순서 뒤집고 관절 추가 → 이름 매핑 검증
    bodies = ["r_thumb_distal"] + [str(x) for x in d["body_names"]][::-1]
    return joints, bodies


def test_mapping_and_conversion():
    joints, bodies = robot_names()
    m = MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES))
    assert m.fps == 50.0 and m.num_frames == 754
    assert [joints[i] for i in m.joint_ids.tolist()] == list(STUDENT_JOINT_NAMES)
    assert [bodies[i] for i in m.body_ids.tolist()] == list(TRACK_BODY_NAMES)
    assert m.anchor_idx == 0
    d = np.load(NPZ, allow_pickle=False)
    bn = [str(x) for x in d["body_names"]]
    i_hand = bn.index("Left_Hand")
    assert np.allclose(m.body_pos_w[:, 1].numpy(), d["body_pos_w"][:, i_hand], atol=1e-6)
    assert np.allclose(m.body_quat_w[:, 1].numpy(), d["body_quat_w"][:, i_hand][:, [1, 2, 3, 0]], atol=1e-6)   # wxyz→xyzw
    assert np.allclose(m.joint_pos.numpy(), d["joint_pos"], atol=1e-6)


def test_body_pos_b_matches_npz_definition():
    joints, bodies = robot_names()
    m = MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES))
    d = np.load(NPZ, allow_pickle=False)
    bn = [str(x) for x in d["body_names"]]
    sel = [bn.index(n) for n in TRACK_BODY_NAMES]
    assert np.allclose(m.body_pos_b.numpy(), d["body_pos_b"][:, sel], atol=2e-4)
    assert np.allclose(m.anchor_lin_vel_b.numpy(), d["body_lin_vel_b"][:, bn.index("base_link")], atol=2e-4)
    assert np.allclose(m.anchor_ang_vel_b.numpy(), d["body_ang_vel_b"][:, bn.index("base_link")], atol=2e-4)


def test_clip_table_single_and_multi():
    joints, bodies = robot_names()
    m = MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES))
    assert m.clip_offsets.tolist() == [0, 754] and torch.allclose(m.clip_weights, torch.tensor([1.0]))
    assert m.clip_end.tolist() == [754] * 754
    m20 = MultiClipMotion(NPZ20, joints, bodies, list(TRACK_BODY_NAMES))
    assert len(m20.clip_names) == 20 and m20.clip_offsets[-1].item() == m20.num_frames
    assert m20.clip_of_frame[m20.clip_offsets[1].item()].item() == 1
    assert m20.clip_end[m20.clip_offsets[1].item() - 1].item() == m20.clip_offsets[1].item()
    assert abs(m20.clip_weights.sum().item() - 1.0) < 1e-6


def test_rejects_wrong_fps_and_missing_names(tmp_path):
    joints, bodies = robot_names()
    with pytest.raises(ValueError):
        MultiClipMotion(NPZ, joints, bodies, list(TRACK_BODY_NAMES), expected_fps=30.0)
    with pytest.raises(ValueError):
        MultiClipMotion(NPZ, joints[:-5], bodies, list(TRACK_BODY_NAMES))
