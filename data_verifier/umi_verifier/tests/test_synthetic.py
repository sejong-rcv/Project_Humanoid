import numpy as np
from umi_verifier.config import load_config
from umi_verifier.sources.synthetic import make_episode, SyntheticSource

def hand_dist(fr):
    return float(np.linalg.norm(fr.left_pose.pos - fr.right_pose.pos))

def test_success_squeeze_narrower_than_box():
    cfg = load_config()
    frames = make_episode("success", cfg)
    dists = [hand_dist(f) for f in frames]
    assert min(dists) < 0.15          # 침투 = 압착
    assert min(dists) > 0.10          # 과침투 금지

def test_success_lifts_and_moves_to_rear():
    cfg = load_config()
    frames = make_episode("success", cfg)
    mid = [(f.left_pose.pos + f.right_pose.pos) / 2 for f in frames]
    zs = [m[2] for m in mid]
    assert max(zs) - min(zs) > 0.10                     # 파지 최저점 대비 리프트 발생
    assert np.linalg.norm(mid[-1][:2] - np.array(cfg["scene"]["box"]["rear_center"][:2])) < 0.25  # 뒷박스 쪽 도달 (안착 후 0.15m 후퇴 포함)

def test_too_wide_never_touches():
    cfg = load_config()
    frames = make_episode("too_wide", cfg)
    assert min(hand_dist(f) for f in frames) > 0.20

def test_drop_widens_during_carry():
    cfg = load_config()
    frames = make_episode("drop", cfg)
    carry = [f for f in frames if 6.5 < f.t < 9.0]
    assert max(hand_dist(f) for f in carry) > 0.25

def test_timestamps_monotonic_30fps():
    cfg = load_config()
    frames = make_episode("success", cfg, fps=30.0)
    ts = np.array([f.t for f in frames])
    assert np.all(np.diff(ts) > 0)
    assert abs(np.median(np.diff(ts)) - 1/30) < 1e-6

def test_source_protocol():
    cfg = load_config()
    src = SyntheticSource(cfg, ["success", "drop"])
    metas = list(src.episodes())
    assert [m.episode_id for m in metas] == ["success", "drop"]
    assert metas[0].num_frames == len(list(src.frames("success")))
