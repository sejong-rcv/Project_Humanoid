"""Trajectory generation (ruckig replacement).

Minimum-jerk interpolation in joint space, sampled at a fixed control rate
so scripts can stream the result via move_j / move_mit. Pure numpy, no
hardware -- unit-testable offline.
"""
from __future__ import annotations

import numpy as np


def min_jerk_s(tau: np.ndarray) -> np.ndarray:
    """Minimum-jerk scaling 0->1 for normalized time tau in [0, 1]."""
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def segment(q0, q1, duration: float, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Min-jerk segment from q0 to q1.

    Returns (t, q) where t has shape (N,) and q has shape (N, dof). The
    sample at the segment start (tau=0) is omitted so segments concatenate
    without duplicated knots; the endpoint q1 is included.
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    n = max(int(round(duration * rate)), 1)
    t = np.arange(1, n + 1) / rate
    s = min_jerk_s(t / duration)[:, None]
    q = q0[None, :] * (1.0 - s) + q1[None, :] * s
    return t, q


def through_waypoints(
    waypoints, seg_duration: float, rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate min-jerk segments through a list of joint waypoints.

    `waypoints[0]` is the start pose. Returns (t, q) with t monotonically
    increasing from 0 and q of shape (N, dof), starting at waypoints[0].
    """
    waypoints = [np.asarray(w, dtype=float) for w in waypoints]
    if len(waypoints) < 2:
        raise ValueError("need at least 2 waypoints (start + 1 target)")

    t_all = [np.array([0.0])]
    q_all = [waypoints[0][None, :]]
    t_offset = 0.0
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        t, q = segment(a, b, seg_duration, rate)
        t_all.append(t + t_offset)
        q_all.append(q)
        t_offset += t[-1]
    return np.concatenate(t_all), np.concatenate(q_all)


def out_and_back(
    q0, delta, seg_duration: float, rate: float, cycles: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """`cycles` of a safe q0 -> q0+delta -> q0 min-jerk wiggle (relative)."""
    q0 = np.asarray(q0, dtype=float)
    delta = np.asarray(delta, dtype=float)
    waypoints = [q0]
    for _ in range(cycles):
        waypoints += [q0 + delta, q0]
    return through_waypoints(waypoints, seg_duration, rate)
