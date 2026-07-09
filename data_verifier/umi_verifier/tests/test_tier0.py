import numpy as np
from umi_verifier.config import load_config
from umi_verifier.sources.synthetic import make_episode
from umi_verifier.verifier.tier0 import check

def test_clean_synthetic_passes():
    cfg = load_config()
    r = check(make_episode("success", cfg), cfg)
    assert r.passed, r.frame_flags
    assert r.tier == 0

def test_teleport_glitch_detected():
    cfg = load_config()
    frames = make_episode("success", cfg)
    frames[50].left_pose.pos = frames[50].left_pose.pos + np.array([0.5, 0, 0])
    r = check(frames, cfg)
    assert not r.passed
    assert "DATA_GLITCH" in r.fail_codes
    assert 50 in r.frame_flags.get("ee_speed", []) or 50 in r.frame_flags.get("ee_accel", [])

def test_below_table_detected():
    cfg = load_config()
    frames = make_episode("success", cfg)
    frames[100].right_pose.pos = np.array([0.8, 0.0, 0.60])  # 테이블 내부
    r = check(frames, cfg)
    assert "below_table" in r.frame_flags

def test_nan_pose_detected():
    cfg = load_config()
    frames = make_episode("success", cfg)
    frames[10].left_pose.pos = np.array([np.nan, 0, 0])
    r = check(frames, cfg)
    assert not r.passed

def test_non_monotonic_detected():
    cfg = load_config()
    frames = make_episode("success", cfg)
    frames[30].t = frames[29].t - 0.01
    r = check(frames, cfg)
    assert "non_monotonic_t" in r.frame_flags
