from pathlib import Path

import numpy as np
from umi_verifier.config import load_config
from umi_verifier.sources.synthetic import make_episode, SyntheticSource

# synthetic 시나리오는 구 씬(box 15x15x10, y-분리, lift -0.5)에 튜닝된 동결 기하다. 2026-07-10
# 실측 박스 갱신으로 default.yaml 은 새 씬이 되었으므로, 이 fixture 들은 구 씬 동결본인
# synthetic_gate_lift50.yaml(synthetic 게이트의 홈 config)에 핀 고정한다. 로직 무변경.
CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "synthetic_gate_lift50.yaml"

def hand_dist(fr):
    return float(np.linalg.norm(fr.left_pose.pos - fr.right_pose.pos))

def test_success_squeeze_narrower_than_box():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    dists = [hand_dist(f) for f in frames]
    assert min(dists) < 0.15          # 침투 = 압착
    assert min(dists) > 0.10          # 과침투 금지

def test_success_lifts_and_moves_to_rear():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    mid = [(f.left_pose.pos + f.right_pose.pos) / 2 for f in frames]
    zs = [m[2] for m in mid]
    assert max(zs) - min(zs) > 0.10                     # 파지 최저점 대비 리프트 발생
    assert np.linalg.norm(mid[-1][:2] - np.array(cfg["scene"]["box"]["rear_center"][:2])) < 0.25  # 뒷박스 쪽 도달 (안착 후 0.15m 후퇴 포함)

def test_too_wide_never_touches():
    # palm 파지에서 손간거리(TCP 간격)의 접촉 임계는 박스폭이 아니라 d_flush = 폭−0.00376
    # (TCP 가 palm 면보다 바깥에 있음 — synthetic.py PALM_OFF_L/R) ≈ 0.1462. 0.16 이면 palm
    # 면이 박스 양면에서 편당 ≥6.9mm 떨어져 '결코 접촉하지 않음'이 보장된다. (구 tip 설계의
    # 0.20 은 구 그리퍼 반경 기준 임계로, palm 접근 간격 open_d=0.18 과 양립 불가라 개정)
    cfg = load_config(CFG_PATH)
    frames = make_episode("too_wide", cfg)
    assert min(hand_dist(f) for f in frames) > 0.16

def test_drop_widens_during_carry():
    cfg = load_config(CFG_PATH)
    frames = make_episode("drop", cfg)
    carry = [f for f in frames if 6.5 < f.t < 9.0]
    assert max(hand_dist(f) for f in carry) > 0.25

def test_timestamps_monotonic_30fps():
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg, fps=30.0)
    ts = np.array([f.t for f in frames])
    assert np.all(np.diff(ts) > 0)
    assert abs(np.median(np.diff(ts)) - 1/30) < 1e-6

def test_source_protocol():
    cfg = load_config(CFG_PATH)
    src = SyntheticSource(cfg, ["success", "drop"])
    metas = list(src.episodes())
    assert [m.episode_id for m in metas] == ["success", "drop"]
    assert metas[0].num_frames == len(list(src.frames("success")))

# ── posture: 기본 top 비트동일 + front(전방 진입) ──────────────────────────────
def test_posture_default_is_top_and_bit_identical():
    # 기본값 posture 미지정 == posture="top" 이 프레임 단위로 비트동일해야 한다(기존 동작 보존).
    cfg = load_config(CFG_PATH)
    for s in ("success", "too_wide", "drop"):
        a = make_episode(s, cfg)                 # 기본(top)
        b = make_episode(s, cfg, posture="top")  # 명시 top
        assert len(a) == len(b)
        for fa, fb in zip(a, b):
            assert fa.t == fb.t
            assert np.array_equal(fa.left_pose.pos, fb.left_pose.pos)
            assert np.array_equal(fa.left_pose.quat, fb.left_pose.quat)
            assert np.array_equal(fa.right_pose.pos, fb.right_pose.pos)
            assert np.array_equal(fa.right_pose.quat, fb.right_pose.quat)

def test_top_posture_is_blade_down_and_descends():
    # top = blade-down R_y(180°) wxyz [0,0,1,0], 앞박스 위(정점 높이)에서 강하 시작.
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg)
    assert np.allclose(frames[0].left_pose.quat, [0.0, 0.0, 1.0, 0.0])
    assert np.allclose(frames[0].right_pose.quat, [0.0, 0.0, 1.0, 0.0])
    mid0 = (frames[0].left_pose.pos + frames[0].right_pose.pos) / 2
    assert mid0[2] > 0.85          # 정점 높이(transit_z=0.87)에서 시작(위→아래 파지)

def test_front_posture_quaternion_is_ry90():
    # front = R_y(+90°) wxyz [0.70710678,0,0.70710678,0], 양팔 동일.
    cfg = load_config(CFG_PATH)
    frames = make_episode("success", cfg, posture="front")
    q = np.array([0.70710678, 0.0, 0.70710678, 0.0])
    assert np.allclose(frames[0].left_pose.quat, q)
    assert np.allclose(frames[0].right_pose.quat, q)

def test_front_approach_is_horizontal_forward():
    # 전방 진입: 접근 구간(첫 2s=60프레임@30fps) 동안 높이 일정(=grasp 높이), x 는 박스로 단조 증가.
    cfg = load_config(CFG_PATH)
    fx = cfg["scene"]["box"]["front_center"][0]
    frames = make_episode("success", cfg, fps=30.0, posture="front")
    mid = np.array([(f.left_pose.pos + f.right_pose.pos) / 2 for f in frames])
    approach = mid[:60]
    assert np.allclose(approach[:, 2], approach[0, 2])      # 접근 중 높이 일정(수평)
    assert np.allclose(approach[0, 2], mid[90][2])          # 접근 높이 == grasp 높이
    assert np.all(np.diff(approach[:, 0]) > 0)              # x 단조 증가(전방 진입)
    assert approach[0, 0] < fx                              # 박스 앞쪽(−x)에서 시작
    assert abs(approach[-1, 0] - fx) < 1e-9                 # 박스 x 에 도달

def test_front_finite_and_min_gap():
    # front 도 유한하고, success 압착 최소 손간격이 과침투(<0.10)하지 않는다.
    cfg = load_config(CFG_PATH)
    for s in ("success", "too_wide", "drop"):
        for f in make_episode(s, cfg, posture="front"):
            assert np.all(np.isfinite(f.left_pose.pos)) and np.all(np.isfinite(f.left_pose.quat))
            assert np.all(np.isfinite(f.right_pose.pos)) and np.all(np.isfinite(f.right_pose.quat))
    fr = make_episode("success", cfg, posture="front")
    assert 0.10 < min(hand_dist(f) for f in fr) < 0.15      # 압착(top 과 동일 산식)

def test_front_drop_widens_during_carry():
    # front drop 도 캐리 구간(6.5<t<9)에 손간거리 > 0.25 계약을 지킨다(개방 창만 앞당겨짐).
    cfg = load_config(CFG_PATH)
    carry = [f for f in make_episode("drop", cfg, posture="front") if 6.5 < f.t < 9.0]
    assert max(hand_dist(f) for f in carry) > 0.25
