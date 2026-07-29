from pathlib import Path

import numpy as np
from umi_verifier.config import load_config

# success_sequence 등 스냅샷 fixture 는 구 씬 기하(box_h 0.10 → lift_z 0.77, rear 상판 0.80 →
# 안착 중심 0.85)를 하드코딩 — 구 씬 동결본 synthetic_gate_lift50.yaml 에 핀 고정
# (2026-07-10 실측 박스 갱신으로 default 는 새 씬). 로직 무변경.
CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "synthetic_gate_lift50.yaml"
from umi_verifier.types import Pose, StepSnapshot
from umi_verifier.verifier.tier2 import check

ID = np.array([1.0, 0, 0, 0])

def P(x, y, z, quat=None):
    return Pose(pos=np.array([x, y, z], dtype=float),
                quat=ID.copy() if quat is None else np.asarray(quat, float))

def snap(t, box_z=0.75, box_x=0.65, lc=False, rc=False, on_table=True, on_rear=False,
         track_err=0.0, vel=0.0, tilt_quat=None):
    ee = P(box_x, 0.08, box_z)
    meas = P(box_x, 0.08 + track_err, box_z)
    return StepSnapshot(
        t=t, cmd_left=ee, cmd_right=P(box_x, -0.08, box_z),
        meas_left=meas, meas_right=P(box_x, -0.08, box_z),
        joint_pos=np.zeros(14),
        box_front_pose=P(box_x, 0.0, box_z, tilt_quat),
        box_front_linvel=np.array([0.0, 0.0, vel]),
        box_rear_pose=P(0.90, 0.0, 0.75),
        left_pad_contact=lc, right_pad_contact=rc,
        front_on_table=on_table, front_on_rear=on_rear)

def success_sequence(cfg):
    """grasp(1s) → lift → carry → place on rear → settle."""
    hz, snaps = 60, []
    for i in range(hz):                       # 접근
        snaps.append(snap(i/hz))
    for i in range(hz):                       # 접촉+리프트
        z = 0.75 + 0.15 * (i/hz)
        snaps.append(snap(1 + i/hz, box_z=z, lc=True, rc=True, on_table=(i < 5)))
    for i in range(2*hz):                     # 운반
        x = 0.65 + 0.25 * (i/(2*hz))
        snaps.append(snap(2 + i/hz, box_z=0.90, box_x=x, lc=True, rc=True, on_table=False))
    for i in range(hz):                       # 안착+정착 (뒷박스 상판 0.80 → 중심 0.85)
        snaps.append(snap(4 + i/hz, box_z=0.85, box_x=0.90, lc=False, rc=False,
                          on_table=False, on_rear=True))
    return snaps

def test_success_passes():
    cfg = load_config(CFG_PATH)
    r = check(success_sequence(cfg), cfg)
    assert r.passed, (r.fail_codes, r.metrics)

def test_never_grasped():
    cfg = load_config(CFG_PATH)
    snaps = [snap(i/60) for i in range(240)]  # 접촉 없음
    r = check(snaps, cfg)
    assert "GRASP_FAIL" in r.fail_codes

def test_drop_during_carry():
    cfg = load_config(CFG_PATH)
    snaps = success_sequence(cfg)[:180]       # 운반 도중까지
    for i in range(60):                        # 접촉 소실 + 낙하
        snaps.append(snap(3 + i/60, box_z=max(0.90 - 0.5*(i/60), 0.75), lc=False, rc=False,
                          on_table=(i > 30)))
    r = check(snaps, cfg)
    assert "DROP" in r.fail_codes

def test_place_miss_offset():
    cfg = load_config(CFG_PATH)
    snaps = success_sequence(cfg)
    for s in snaps[-60:]:
        s.box_front_pose.pos[0] = 0.96        # 뒷박스 중심 0.90에서 6cm 오프셋
    r = check(snaps, cfg)
    assert "PLACE_MISS" in r.fail_codes

def test_tracking_diverge():
    cfg = load_config(CFG_PATH)
    snaps = success_sequence(cfg)
    for s in snaps[60:120]:                    # 1초간 8cm 추종 오차
        s.meas_left.pos[1] = s.cmd_left.pos[1] + 0.08
    r = check(snaps, cfg)
    assert "TRACKING_DIVERGE" in r.fail_codes

def test_nan_unstable():
    cfg = load_config(CFG_PATH)
    snaps = success_sequence(cfg)
    snaps[100].box_front_pose.pos[2] = np.nan
    r = check(snaps, cfg)
    assert r.fail_codes == ["SIM_UNSTABLE"]

def test_nan_quat_unstable():
    # 쿼터니언이 NaN이면 tilt 계산이 NaN이 되어 place_ok 비교가 조용히 False로 빠지고
    # PLACE_MISS로 오판정될 수 있다 — _finite_snap이 이를 잡아 SIM_UNSTABLE이어야 한다.
    cfg = load_config(CFG_PATH)
    snaps = success_sequence(cfg)
    snaps[100].box_front_pose.quat[0] = np.nan
    r = check(snaps, cfg)
    assert r.fail_codes == ["SIM_UNSTABLE"]

def test_duplicate_timestamps_no_crash():
    cfg = load_config(CFG_PATH)
    snaps = success_sequence(cfg)
    # 동일 t 스냅샷이 섞여도 check()가 크래시 없이 판정해야 함
    snaps[100].t = snaps[99].t
    r = check(snaps, cfg)
    assert r.passed, (r.fail_codes, r.metrics)
