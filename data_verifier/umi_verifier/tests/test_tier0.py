from pathlib import Path

import numpy as np
from umi_verifier.config import load_config

# fixture(make_episode 합성 궤적)는 구 씬(box 15x15x10)에 튜닝된 동결 기하 — 구 씬 동결본
# synthetic_gate_lift50.yaml 에 핀 고정(2026-07-10 실측 박스 갱신으로 default 는 새 씬). 로직 무변경.
CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "synthetic_gate_lift50.yaml"
from umi_verifier.sources.synthetic import make_episode
from umi_verifier.verifier.tier0 import check

def test_clean_synthetic_passes():
    cfg = load_config(CFG_PATH)
    r = check(make_episode("success", cfg), cfg)
    assert r.passed, r.frame_flags
    assert r.tier == 0

def test_teleport_glitch_detected():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    frames[50].left_pose.pos = frames[50].left_pose.pos + np.array([0.5, 0, 0])
    r = check(frames, cfg)
    assert not r.passed
    assert "DATA_GLITCH" in r.fail_codes
    assert 50 in r.frame_flags.get("ee_speed", []) or 50 in r.frame_flags.get("ee_accel", [])

def test_below_table_detected():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    frames[100].right_pose.pos = np.array([0.8, 0.0, 0.60])  # 테이블 내부
    r = check(frames, cfg)
    assert "below_table" in r.frame_flags

def test_nan_pose_detected():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    frames[10].left_pose.pos = np.array([np.nan, 0, 0])
    r = check(frames, cfg)
    assert not r.passed
    assert "nan_pose" in r.frame_flags

def test_non_monotonic_detected():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    frames[30].t = frames[29].t - 0.01
    r = check(frames, cfg)
    assert "non_monotonic_t" in r.frame_flags

def test_out_of_workspace_detected():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    frames[50].left_pose.pos = np.array([2.0, 0.0, 1.0])  # norm 2.24 > workspace_radius 1.5
    r = check(frames, cfg)
    # a 2.0m x-jump will also trip ee_speed; assert only what this test targets
    assert "out_of_workspace" in r.frame_flags
    assert "DATA_GLITCH" in r.fail_codes

def test_dt_jitter_detected():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    fps = 30.0
    dt_nom = 1.0 / fps
    for i, f in enumerate(frames):
        f.t = i * dt_nom
    frames[40].t = frames[39].t + 0.10
    offset = 0.10 - dt_nom
    for i in range(41, len(frames)):
        frames[i].t = i * dt_nom + offset
    r = check(frames, cfg)
    assert "dt_jitter" in r.frame_flags
    assert 40 in r.frame_flags["dt_jitter"]
    assert "non_monotonic_t" not in r.frame_flags

def test_grasp_dist_jump_detected():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    start_idx = None
    for i, f in enumerate(frames):
        d = np.linalg.norm(f.left_pose.pos - f.right_pose.pos)
        if d < 0.15:
            start_idx = i
            break
    assert start_idx is not None
    idx = start_idx + 5
    frames[idx].left_pose.pos = frames[idx].left_pose.pos + np.array([0.0, 0.05, 0.0])
    r = check(frames, cfg)
    # this displacement may also trip ee_speed; assert only grasp_dist_jump
    assert "grasp_dist_jump" in r.frame_flags
