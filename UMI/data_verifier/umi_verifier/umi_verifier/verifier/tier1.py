import numpy as np
from umi_verifier.types import TierResult

def check(results, ts, cfg) -> TierResult:
    c1 = cfg["tier1"]
    flags, codes = {}, set()
    max_jv = 0.0
    n = len(results)
    for i, r in enumerate(results):
        if r.world_collision:
            codes.add("WORLD_COLLISION"); flags.setdefault("world_collision", []).append(i)
        elif r.self_collision:
            codes.add("SELF_COLLISION"); flags.setdefault("self_collision", []).append(i)
        elif not r.success:
            codes.add("REACH_FAIL"); flags.setdefault("reach_fail", []).append(i)
        elif r.pos_err > c1["max_pos_err"] or r.rot_err > c1["max_rot_err"]:
            codes.add("REACH_FAIL"); flags.setdefault("residual", []).append(i)
    for i in range(1, n):
        a, b = results[i - 1], results[i]
        if a.success and b.success:
            dt = max(ts[i] - ts[i - 1], 1e-6)
            jv = float(np.max(np.abs(b.q - a.q)) / dt)
            max_jv = max(max_jv, jv)
            if jv > c1["max_joint_vel"]:
                codes.add("JOINT_LIMIT"); flags.setdefault("joint_vel", []).append(i)
    succ = sum(1 for r in results if r.success)
    return TierResult(
        tier=1, passed=len(codes) == 0, fail_codes=sorted(codes),
        metrics={"ik_success_rate": succ / max(n, 1),
                 "max_pos_err": float(max((r.pos_err for r in results), default=0)),
                 "max_rot_err": float(max((r.rot_err for r in results), default=0)),
                 "max_joint_vel": max_jv},
        frame_flags=flags)
