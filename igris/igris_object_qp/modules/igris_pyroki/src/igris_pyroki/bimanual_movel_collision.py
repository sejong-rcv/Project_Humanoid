"""Collision-distance velocity constraints for the command-free MoveL QP."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from igris_pyroki.bimanual_movel import LinearVelocityConstraints


def signed_distance_velocity_damper(
    signed_distance: float,
    distance_gradient: Sequence[float],
    *,
    safety_distance: float,
    influence_distance: float,
    gain: float,
    label: str = "collision_distance_damper",
) -> LinearVelocityConstraints | None:
    """Compile one signed-distance damper or return ``None`` when inactive.

    ``distance_gradient`` is the caller's row ``Jd`` in joint-velocity
    coordinates and must use the convention ``d_dot = Jd @ qdot``.  For
    ``d < influence_distance`` the returned hard row is::

        Jd @ qdot >= -gain * (d - safety_distance)

    Thus permitted inward speed decreases linearly on approach, and a state
    already inside the safety distance requires positive outward motion.
    Collision geometry and gradient generation remain outside this helper.
    """

    distance = float(signed_distance)
    safety = float(safety_distance)
    influence = float(influence_distance)
    gain_value = float(gain)
    if not all(math.isfinite(value) for value in (distance, safety, influence, gain_value)):
        raise ValueError("distance and damper parameters must be finite")
    if influence <= safety:
        raise ValueError("influence_distance must exceed safety_distance")
    if gain_value <= 0.0:
        raise ValueError("gain must be positive")
    try:
        gradient = np.array(distance_gradient, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("distance_gradient must be a finite non-empty vector") from exc
    if gradient.ndim != 1 or gradient.size == 0 or not np.isfinite(gradient).all():
        raise ValueError("distance_gradient must be a finite non-empty vector")
    if not np.any(gradient):
        raise ValueError("distance_gradient must contain a nonzero value")
    if distance >= influence:
        return None
    lower = np.asarray([-gain_value * (distance - safety)], dtype=np.float64)
    return LinearVelocityConstraints(
        gradient[None, :],
        lower,
        np.asarray([np.inf]),
        label,
    )


__all__ = ["signed_distance_velocity_damper"]
