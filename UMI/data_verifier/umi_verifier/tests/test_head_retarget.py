import numpy as np
import pytest

from umi_verifier.lift.head_retarget import J1_HI, LIMIT_MARGIN, build_head_track

CFG = {"head": {"filter_window_s": 0.5, "rate_max": 1.0}}


def _quat_pitch(a):  # 순수 +Y(pitch) 회전, wxyz
    return [np.cos(a / 2), 0.0, np.sin(a / 2), 0.0]


def _quat_yaw(b):    # 순수 +Z(yaw) 회전, wxyz
    return [np.cos(b / 2), 0.0, 0.0, np.sin(b / 2)]


def test_identity_and_pure_axes():
    t = np.arange(0, 2, 1 / 15)
    n = len(t)
    head, qd, w = build_head_track(t, [[1.0, 0.0, 0.0, 0.0]] * n, CFG)
    assert np.allclose(head, 0.0) and not w
    head, _, _ = build_head_track(t, [_quat_pitch(0.4)] * n, CFG)
    assert np.allclose(head[:, 0], 0.4, atol=1e-9) and np.allclose(head[:, 1], 0.0)
    head, _, _ = build_head_track(t, [_quat_yaw(0.2)] * n, CFG)
    assert np.allclose(head[:, 1], 0.2, atol=1e-9) and np.allclose(head[:, 0], 0.0)


def test_limit_clamp_warns():
    t = np.arange(0, 2, 1 / 15)
    head, _, w = build_head_track(t, [_quat_pitch(1.2)] * len(t), CFG)  # 1.2 > J1_HI
    assert head[:, 0].max() <= J1_HI - LIMIT_MARGIN + 1e-12
    assert w


def test_filter_and_qd():
    t = np.arange(0, 4, 1 / 15)
    rng = np.random.default_rng(0)
    quats = [_quat_pitch(0.3 + e) for e in rng.normal(0.0, 0.02, len(t))]
    head, qd, _ = build_head_track(t, quats, CFG)
    assert head[:, 0].std() < 0.02 * 0.7   # 저역필터가 지터 억제
    assert qd[0, 0] == 0.0                  # 첫 점 qd = 0 (전진차분 규약)


def test_rate_limit_binds():
    """rate_max 가 실제로 걸리는 스텝 입력 — 프레임 간 변화가 상한으로 제한되고 결국 목표 도달."""
    fps = 15.0
    t = np.arange(0, 3, 1 / fps)
    quats = [_quat_pitch(0.0 if tt < 1.0 else 0.5) for tt in t]
    cfg = {"head": {"filter_window_s": 0.5, "rate_max": 0.3}}   # 필터 후 램프 ≈0.94rad/s > 0.3
    head, _, _ = build_head_track(t, quats, cfg)
    step = np.abs(np.diff(head[:, 0]))
    assert step.max() <= 0.3 / fps + 1e-12                 # 상한 준수
    assert step.max() > 0.29 / fps                         # 실제로 상한에서 걸림(사문화 방지)
    assert head[-1, 0] == pytest.approx(0.5, abs=1e-6)     # 결국 목표 도달
    assert (np.diff(head[:, 0]) >= -1e-12).all()           # 단조 상승
