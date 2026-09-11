import pickle
from pathlib import Path

import numpy as np
import pytest

import motion_common as mc
import pkl_to_npz as pn

SAMPLES = Path("/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/motion")


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def synth_pkl(model, data, path, n=61, fps=30.0):
    rp0, rq0, dof0 = mc.keyframe_pose(model)
    t = np.arange(n) / fps
    rp = rp0[None] + np.stack([0.1 * t, np.zeros(n), np.zeros(n)], 1)
    rq = mc.quat_mul(mc.quat_from_yaw(0.3 * t), np.tile(rq0, (n, 1)))
    dof = np.tile(dof0, (n, 1)); dof[:, mc.mjcf_joint_names(model).index("Joint_Hip_Pitch_Left")] += 0.2 * np.sin(2 * np.pi * t)
    with open(path, "wb") as f:
        pickle.dump({"fps": fps, "root_pos": rp, "root_rot": rq[:, [1, 2, 3, 0]], "dof_pos": dof,
                     "local_body_pos": np.zeros((n, 34, 3)), "link_body_list": mc.mjcf_body_names(model)}, f)
    return path


@pytest.mark.parametrize("name", ["recorded_arms.npz", "recorded_walk_2.npz", "right_arm_finger_sequence.npz"])
def test_check_passes_on_robros_samples(name):
    assert pn.check_npz(SAMPLES / name) == []


def test_single_clip_contract(md, tmp_path):
    model, data = md
    src = synth_pkl(model, data, tmp_path / "a.pkl")
    out = tmp_path / "a.npz"
    pn.main([str(src), "--out", str(out)])
    assert pn.check_npz(out) == []
    d = np.load(out, allow_pickle=False)
    T = d["joint_pos"].shape[0]
    assert float(d["fps"]) == 50.0 and T == 101                               # 2.0 s → 101 프레임
    assert d["joint_pos"].shape == (T, 23) and d["body_pos_w"].shape == (T, 34, 3)
    assert d["joint_pos"].dtype == np.float32 and d["clip_offsets"].dtype == np.int64
    assert d["joint_names"].tolist() == list(mc.POLICY_JOINT_NAMES)
    assert d["body_names"].tolist() == list(mc.NPZ_BODY_NAMES)
    assert str(d["local_frame_body_name"]) == "base_link"
    assert d["clip_offsets"].tolist() == [0, T] and d["clip_names"].tolist() == ["a"] and d["clip_weights"][0] == T
    # base 프레임 정의: pos_b = R_bᵀ(p − p_b), quat_b[base] = identity, quat 부호 연속
    b = 0
    R = mc.quat_to_mat(d["body_quat_w"][:, b].astype(np.float64))
    est = np.einsum("tji,tkj->tki", R, d["body_pos_w"] - d["body_pos_w"][:, b:b + 1])
    assert np.allclose(est, d["body_pos_b"], atol=1e-4)
    assert np.allclose(np.abs(d["body_quat_b"][:, b, 0]), 1, atol=1e-5)
    assert np.all((d["body_quat_w"][1:] * d["body_quat_w"][:-1]).sum(-1) > 0)
    # 속도: 중앙차분과 일치, 각속도 z ≈ 0.3 rad/s
    dt = 1 / 50.0
    fd = (d["body_pos_w"][2:, b] - d["body_pos_w"][:-2, b]) / (2 * dt)
    assert np.allclose(d["body_lin_vel_w"][1:-1, b], fd, atol=1e-3)
    assert np.allclose(d["body_ang_vel_w"][5:-5, b, 2], 0.3, atol=0.02)
    # 관절 매핑: Joint_Hip_Pitch_Left 는 정식 순서 11번
    jp = d["joint_pos"][:, 11]
    assert jp.max() - jp.min() > 0.3


def test_check_reports_errors(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, fps=np.float32(50.0), joint_pos=np.zeros((5, 23), np.float32))
    errs = pn.check_npz(bad)
    assert errs and any("body_pos_w" in e for e in errs)


def test_multi_clip_segments_and_weights(md, tmp_path):
    model, data = md
    a = synth_pkl(model, data, tmp_path / "a.pkl", n=61)
    b = synth_pkl(model, data, tmp_path / "b.pkl", n=91)
    seg = tmp_path / "segments.jsonl"
    seg.write_text('{"path": "b.pkl", "fps": 30.0, "segments": [[0, 31], [30, 91]]}\n')
    out = tmp_path / "m.npz"
    pn.main([str(a), "--segments", str(seg), "--segments-root", str(tmp_path), "--weight", "a=5",
             "--out", str(out), "--check"])
    d = np.load(out, allow_pickle=False)
    assert d["clip_names"].tolist() == ["a", "b_seg0", "b_seg1"]
    n_a, n_b0, n_b1 = 101, 51, 101                            # 2.0 s, 1.0 s, 2.0 s @ 50 Hz
    assert d["clip_offsets"].tolist() == [0, n_a, n_a + n_b0, n_a + n_b0 + n_b1]
    assert np.allclose(d["clip_weights"], [5 * n_a, n_b0, n_b1])
    assert ";" in str(d["source_motion_library"])


def test_render_writes_video(md, tmp_path):
    model, data = md
    src = synth_pkl(model, data, tmp_path / "a.pkl", n=31)
    out = tmp_path / "a.npz"
    pn.main([str(src), "--out", str(out), "--render", str(tmp_path / "a.mp4")])
    assert (tmp_path / "a.mp4").stat().st_size > 1000
