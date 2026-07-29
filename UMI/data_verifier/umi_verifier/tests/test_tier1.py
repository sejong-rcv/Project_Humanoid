import numpy as np
from umi_verifier.config import load_config
from umi_verifier.types import IKFrameResult
from umi_verifier.verifier.tier1 import check

def ok(q=None):
    return IKFrameResult(success=True, q=np.zeros(14) if q is None else q,
                         pos_err=0.001, rot_err=0.01)

def test_all_ok_passes():
    cfg = load_config()
    rs = [ok() for _ in range(10)]
    r = check(rs, [i/30 for i in range(10)], cfg)
    assert r.passed and r.tier == 1
    assert r.metrics["ik_success_rate"] == 1.0

def test_reach_fail():
    cfg = load_config()
    rs = [ok() for _ in range(10)]
    rs[3] = IKFrameResult(success=False, q=np.zeros(14), pos_err=0.5, rot_err=0.5)
    r = check(rs, [i/30 for i in range(10)], cfg)
    assert "REACH_FAIL" in r.fail_codes and 3 in r.frame_flags["reach_fail"]

def test_collision_codes():
    cfg = load_config()
    rs = [ok() for _ in range(4)]
    rs[1] = IKFrameResult(success=False, q=np.zeros(14), pos_err=0, rot_err=0, world_collision=True)
    rs[2] = IKFrameResult(success=False, q=np.zeros(14), pos_err=0, rot_err=0, self_collision=True)
    r = check(rs, [i/30 for i in range(4)], cfg)
    assert "WORLD_COLLISION" in r.fail_codes and "SELF_COLLISION" in r.fail_codes
    assert "REACH_FAIL" not in r.fail_codes

def test_joint_velocity_limit():
    cfg = load_config()
    q_fast = np.zeros(14); q_fast[0] = 0.5   # 1/30s에 0.5rad = 15rad/s
    rs = [ok(), ok(q_fast), ok(q_fast)]
    r = check(rs, [0, 1/30, 2/30], cfg)
    assert "JOINT_LIMIT" in r.fail_codes and 1 in r.frame_flags["joint_vel"]

def test_residual_flagged():
    cfg = load_config()
    rs = [ok() for _ in range(3)]
    rs[2] = IKFrameResult(success=True, q=np.zeros(14), pos_err=0.02, rot_err=0.0)
    r = check(rs, [0, 1/30, 2/30], cfg)
    assert "REACH_FAIL" in r.fail_codes and 2 in r.frame_flags["residual"]
