import pickle

import numpy as np
import pytest

import motion_common as mc
import teleop_pkl_to_gmr as tp


def make_teleop_chunk(model, data, n=186, fps_real=92.5, yaw_rate=0.5):
    """키프레임 자세로 루트만 등속 회전·이동하는 합성 청크 (xrobot_teleop_to_robot_w_hand 저장 스키마)."""
    rp0, rq0, dof0 = mc.keyframe_pose(model)
    t = np.arange(n) / fps_real
    root_pos = rp0[None] + np.stack([0.1 * t, np.zeros(n), np.zeros(n)], 1)
    root_rot = mc.quat_mul(mc.quat_from_yaw(yaw_rate * t), np.tile(rq0, (n, 1)))   # wxyz
    dof31 = np.concatenate([np.tile(dof0, (n, 1)), np.zeros((n, 2))], 1)
    xpos, _ = mc.fk_traj(model, data, root_pos, root_rot, dof31[:, :29])
    names = mc.mjcf_body_names(model)
    keybody = [b for b in names if b != "base_link"]                 # 텔레옵은 base_link 없이 33
    kb = xpos[:, [names.index(b) for b in keybody]]
    return {
        "fps": 30.0, "root_pos": root_pos, "root_rot": root_rot, "dof_pos": dof31,
        "keybody_pos_world": kb, "link_body_list": keybody, "local_body_pos": None,
        "record_meta": {"source": "xrobot_teleop_to_robot_w_hand", "num_frames": n,
                        "record_start_unix": 1000.0, "record_end_unix": 1000.0 + (n - 1) / fps_real,
                        "target_fps": 100.0, "saved_fps": 30.0},
    }


@pytest.fixture(scope="module")
def md():
    return mc.load_model()


def test_normalize_schema_and_timing(md):
    model, data = md
    d = make_teleop_chunk(model, data)
    out, err = tp.normalize_teleop(d, model, data)
    assert out["fps"] == 30.0 and out["dof_pos"].shape == (61, 29)
    assert out["root_rot"].shape == (61, 4) and out["local_body_pos"].shape == (61, 34, 3)
    assert list(out["link_body_list"]) == mc.mjcf_body_names(model)
    assert np.allclose(out["local_body_pos"][:, 0], 0)                 # base_link 는 루트
    assert err < 1e-3
    # xyzw: 마지막 프레임 yaw = 0.5 rad/s × 2 s
    q_wxyz = out["root_rot"][:, [3, 0, 1, 2]]
    assert np.isclose(mc.yaw_from_quat(q_wxyz)[-1], 1.0, atol=1e-3)
    assert np.isclose(out["record_meta"]["fps_real"], 92.5)
    assert out["record_meta"]["source"] == "teleop_pkl_to_gmr"          # AMASS 경로로 인식돼야 한다
    assert out["record_meta"]["source_original"] == tp.TELEOP_SOURCE


def test_normalize_rejects_non_teleop(md):
    model, data = md
    with pytest.raises(ValueError):
        tp.normalize_teleop({"record_meta": {"source": "other"}}, model, data)


def test_cli_roundtrip(md, tmp_path):
    model, data = md
    src = tmp_path / "chunk.pkl"
    with open(src, "wb") as f:
        pickle.dump(make_teleop_chunk(model, data), f)
    dst = tmp_path / "out.pkl"
    tp.main(["--pkl", str(src), "--out", str(dst)])
    with open(dst, "rb") as f:
        out = pickle.load(f)
    assert out["dof_pos"].shape == (61, 29) and out["record_meta"]["normalized_by"] == "teleop_pkl_to_gmr.py"
