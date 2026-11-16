from __future__ import annotations

import numpy as np
import pytest

from igris_pyroki.bimanual_movel import VelocityBounds, solve_bimanual_movel
from igris_pyroki.bimanual_movel_collision import signed_distance_velocity_damper


N_JOINTS = 14


def _collision_approach(distance: float, *, upper: float = 1.0):
    left_j = np.zeros((6, N_JOINTS))
    right_j = np.zeros((6, N_JOINTS))
    right_j[0, 0] = 1.0
    gradient = np.zeros(N_JOINTS)
    gradient[0] = 1.0
    damper = signed_distance_velocity_damper(
        distance,
        gradient,
        safety_distance=0.05,
        influence_distance=0.20,
        gain=2.0,
    )
    constraints = () if damper is None else (damper,)
    return solve_bimanual_movel(
        right_j,
        np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        left_j,
        np.zeros(6),
        np.zeros(N_JOINTS),
        VelocityBounds(-np.ones(N_JOINTS), np.r_[upper, np.ones(13)]),
        linear_velocity_constraints=constraints,
    )


def test_damper_is_inactive_outside_or_at_influence_distance() -> None:
    gradient = np.r_[1.0, np.zeros(13)]

    assert signed_distance_velocity_damper(
        0.20,
        gradient,
        safety_distance=0.05,
        influence_distance=0.20,
        gain=2.0,
    ) is None
    assert signed_distance_velocity_damper(
        0.30,
        gradient,
        safety_distance=0.05,
        influence_distance=0.20,
        gain=2.0,
    ) is None
    result = _collision_approach(0.20)
    assert result.success
    assert result.qdot[0] < -0.99


def test_damper_progressively_caps_inward_speed_near_safety() -> None:
    distances = (0.15, 0.10, 0.06)
    results = [_collision_approach(distance) for distance in distances]
    expected_lower = np.asarray([-0.20, -0.10, -0.02])

    assert all(result.success for result in results)
    np.testing.assert_allclose(
        [result.qdot[0] for result in results], expected_lower, atol=1.0e-9
    )
    assert all(
        result.diagnostics.active_linear_constraints
        == ("collision_distance_damper:lower[0]",)
        for result in results
    )


def test_damper_requires_outward_motion_inside_safety_distance() -> None:
    result = _collision_approach(0.03)

    assert result.success, result.reasons
    np.testing.assert_allclose(result.qdot[0], 0.04, atol=1.0e-9)


def test_damper_conflict_with_box_fails_closed() -> None:
    result = _collision_approach(0.03, upper=0.0)

    assert not result.success
    assert result.qdot is None
    assert result.reasons == ("linear_velocity_constraints_infeasible",)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"signed_distance": np.nan},
        {"gain": 0.0},
        {"safety_distance": 0.2, "influence_distance": 0.1},
        {"distance_gradient": np.zeros(N_JOINTS)},
    ],
)
def test_invalid_damper_inputs_are_rejected(kwargs: dict[str, object]) -> None:
    inputs: dict[str, object] = {
        "signed_distance": 0.1,
        "distance_gradient": np.r_[1.0, np.zeros(13)],
        "safety_distance": 0.05,
        "influence_distance": 0.2,
        "gain": 2.0,
    }
    inputs.update(kwargs)
    with pytest.raises(ValueError):
        signed_distance_velocity_damper(**inputs)
