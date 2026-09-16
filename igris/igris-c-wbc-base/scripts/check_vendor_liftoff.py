#!/usr/bin/env python3
"""Reject planted-foot forward rollouts. This does not certify heading or carrying."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_knee_validation import qualified_touchdowns


def check_liftoff(a, summary):
    t = a["t"]
    moving = (t >= 5) & (t < 20)
    indices = np.flatnonzero(moving)
    events = [(i, foot) for i, foot in qualified_touchdowns(t, a["foot_force"] > 5) if moving[i]]
    counts = [sum(foot == side for _, foot in events) for side in range(2)]
    dx, seconds, height = 0., 0., np.zeros(2)
    if len(indices) > 1:
        dx = float(a["body_pose"][indices[-1], 0, 0] - a["body_pose"][indices[0], 0, 0])
        seconds = float(t[indices[-1]] - t[indices[0]])
        height = np.ptp(a["body_pose"][moving, 2:4, 2], axis=0)
    gap = float(np.diff(t).max()) if len(t) > 1 else float("inf")
    return {
        "touchdowns_L_R": counts, "forward_m": dx, "moving_seconds": seconds,
        "foot_body_height_range_m": height.tolist(), "maximum_sample_gap_s": gap,
        "stop_reason": summary["stop_reason"],
        "passed": bool(min(counts) >= 3 and seconds >= 14.9 and gap <= .04
                       and dx > .3 * summary["speed_m_s"] * seconds and height.min() > .005
                       and summary["stop_reason"] == "completed"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--require-liftoff", action="store_true")
    args = parser.parse_args()
    with np.load(args.trial / "rollout.npz") as data:
        result = check_liftoff(data, json.loads((args.trial / "summary.json").read_text()))
    (args.trial / "liftoff_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.require_liftoff and not result["passed"]:
        raise SystemExit(1)
