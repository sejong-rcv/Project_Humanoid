"""A sliding or briefly airborne robot must not pass sustained forward liftoff."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from check_vendor_liftoff import check_liftoff


def test_reject_planted_feet_and_sampling_gaps_but_accept_repeated_swings():
    t = np.arange(1500)*.02
    body = np.zeros((len(t), 4, 7))
    body[:, 0, 0] = .05*np.clip(t-5, 0, 15)
    force = np.full((len(t), 2), 300.)
    a = {"t": t, "body_pose": body, "foot_force": force}
    summary = {"stop_reason": "completed", "speed_m_s": .05}
    assert not check_liftoff(a, summary)["passed"]
    for foot in range(2):
        swing = (t >= 5) & (t < 20) & ((t + foot*.5) % 1. < .2)
        force[swing, foot] = 0.
        body[swing, 2+foot, 2] = .02
    assert check_liftoff(a, summary)["passed"]
    a["t"] = t.copy()
    a["t"][750:] += .1
    assert not check_liftoff(a, summary)["passed"]
    assert not check_liftoff({k: v[:100] for k, v in a.items()}, summary)["passed"]
