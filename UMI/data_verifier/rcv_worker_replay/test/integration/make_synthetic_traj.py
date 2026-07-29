#!/usr/bin/env python3
"""mock 통합 테스트용 합성 traj — 한계 중앙 부근 소진폭 사인, 10초 @30Hz.

최대 속도 = AMP * 2π * FREQ = 0.2 * 2π * 0.2 ≈ 0.25 rad/s (한계 2.5 의 1/10).
사용: python3 make_synthetic_traj.py --out /tmp/synthetic.traj.json [--verdict PASS|FAIL]
"""
import argparse
import json
import math

JOINTS = [f"arm_l_joint{i}" for i in range(1, 8)] + [f"arm_r_joint{i}" for i in range(1, 8)]
# 각 조인트 한계 중앙 부근의 안전 중심 자세 (arm_l_joint2 하한 0.0, arm_r_joint2 상한 0.0 주의)
CENTER = [0.0, 0.6, 0.0, -0.9, 0.0, 0.0, 0.0,
          0.0, -0.6, 0.0, -0.9, 0.0, 0.0, 0.0]
AMP, FREQ, DUR, FPS = 0.2, 0.2, 10.0, 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--verdict", default="PASS")
    args = ap.parse_args()
    n = int(DUR * FPS) + 1
    points = []
    for i in range(n):
        t = i / FPS
        w = 2 * math.pi * FREQ
        q = [c + AMP * math.sin(w * t + 0.3 * j) for j, c in enumerate(CENTER)]
        qd = [AMP * w * math.cos(w * t + 0.3 * j) for j in range(14)]
        points.append({"t": t, "q": q, "qd": qd})
    doc = {"schema": "rcv_worker_traj/v1", "episode": "synthetic_mock",
           "verdict": args.verdict, "created": "synthetic",
           "joint_names": JOINTS,
           "locked_joints": {"lift_joint": -0.5, "head_joint1": 0.0, "head_joint2": 0.0},
           "rate_hz": FPS, "points": points}
    with open(args.out, "w") as f:
        json.dump(doc, f)
    print(f"생성: {args.out} ({n} 포인트, verdict={args.verdict})")


if __name__ == "__main__":
    main()
