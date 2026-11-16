from __future__ import annotations

import numpy as np
import pytest

from igris_pyroki.bimanual_movel import (
    BimanualMoveLConfig,
    LinearVelocityConstraints,
    RigidRelativeConstraint,
    VelocityBounds,
    solve_bimanual_movel,
)


N_JOINTS = 14
WIDE_BOUNDS = VelocityBounds(
    -np.ones(N_JOINTS), np.ones(N_JOINTS), "joint_velocity"
)


def _independent_hands() -> tuple[np.ndarray, np.ndarray]:
    left = np.zeros((6, N_JOINTS))
    right = np.zeros((6, N_JOINTS))
    left[:, :6] = np.eye(6)
    right[:, 7:13] = np.eye(6)
    return left, right


def _solve(
    right_j: np.ndarray,
    right_v: np.ndarray,
    left_j: np.ndarray,
    left_v: np.ndarray,
    previous: np.ndarray | None = None,
    bounds: VelocityBounds = WIDE_BOUNDS,
    **kwargs: object,
):
    return solve_bimanual_movel(
        right_j,
        right_v,
        left_j,
        left_v,
        np.zeros(N_JOINTS) if previous is None else previous,
        bounds,
        **kwargs,
    )


def test_repeated_identical_stationary_targets_are_zero_and_non_alternating() -> None:
    left_j, right_j = _independent_hands()
    previous = np.zeros(N_JOINTS)
    outputs = []

    for _ in range(20):
        result = _solve(
            right_j,
            np.zeros(6),
            left_j,
            np.zeros(6),
            previous,
        )
        assert result.success, result.reasons
        assert np.isfinite(result.qdot).all()
        outputs.append(result.qdot.copy())
        previous = result.qdot

    np.testing.assert_allclose(outputs, 0.0, atol=1.0e-14)
    np.testing.assert_array_equal(np.diff(np.asarray(outputs), axis=0), 0.0)


def test_small_reachable_right_target_has_correct_sign_and_bounded_follower_residual() -> None:
    # Both hands compete for one Cartesian coordinate.  The higher right-hand
    # weight must win without making the left task a hard priority level.
    left_j = np.zeros((6, N_JOINTS))
    right_j = np.zeros((6, N_JOINTS))
    left_j[0, 0] = 1.0
    right_j[0, 0] = 1.0
    right_target = np.array([0.04, 0.0, 0.0, 0.0, 0.0, 0.0])
    left_target = np.array([-0.01, 0.0, 0.0, 0.0, 0.0, 0.0])

    result = _solve(right_j, right_target, left_j, left_target)

    assert result.success, result.reasons
    achieved_right = right_j @ result.qdot
    assert achieved_right[0] > 0.0
    assert result.diagnostics.right_residual_norm < result.diagnostics.left_residual_norm
    assert result.diagnostics.left_residual_norm < 0.05


def test_continuity_is_explicit_and_biases_toward_previous_qdot() -> None:
    left_j, right_j = _independent_hands()
    previous = np.full(N_JOINTS, 0.2)
    without = _solve(
        right_j,
        np.zeros(6),
        left_j,
        np.zeros(6),
        previous,
        config=BimanualMoveLConfig(qdot_continuity_weight=0.0),
    )
    with_continuity = _solve(
        right_j,
        np.zeros(6),
        left_j,
        np.zeros(6),
        previous,
        config=BimanualMoveLConfig(qdot_continuity_weight=1.0),
    )

    assert without.success and with_continuity.success
    assert np.linalg.norm(with_continuity.qdot - previous) < np.linalg.norm(
        without.qdot - previous
    )


def test_rigid_relative_mode_satisfies_captured_linearized_equality() -> None:
    left_j, right_j = _independent_hands()
    rigid = RigidRelativeConstraint.from_hand_jacobians(left_j, right_j)
    right_target = np.array([0.03, -0.02, 0.01, 0.0, 0.015, 0.0])

    result = _solve(
        right_j,
        right_target,
        left_j,
        np.zeros(6),
        rigid_relative_constraint=rigid,
    )

    assert result.success, result.reasons
    residual = rigid.jacobian @ result.qdot - rigid.target_velocity
    assert np.linalg.norm(residual, ord=np.inf) <= 1.0e-9
    assert result.diagnostics.relative_equality_residual_norm <= 1.0e-9
    np.testing.assert_allclose(left_j @ result.qdot, right_j @ result.qdot, atol=1.0e-9)


def test_infeasible_rigid_relative_mode_returns_no_candidate() -> None:
    left_j, right_j = _independent_hands()
    equality = np.zeros((1, N_JOINTS))
    equality[0, 0] = 1.0
    rigid = RigidRelativeConstraint(equality, np.array([0.5]))
    narrow = VelocityBounds(
        -0.1 * np.ones(N_JOINTS), 0.1 * np.ones(N_JOINTS), "narrow"
    )

    result = _solve(
        right_j,
        np.zeros(6),
        left_j,
        np.zeros(6),
        bounds=narrow,
        rigid_relative_constraint=rigid,
    )

    assert not result.success
    assert result.qdot is None and result.velocity is None
    assert result.reasons == ("rigid_relative_constraint_infeasible",)


def test_accepted_result_is_inside_velocity_position_and_acceleration_boxes() -> None:
    left_j, right_j = _independent_hands()
    target = np.full(6, 0.8)
    velocity = VelocityBounds(
        -0.5 * np.ones(N_JOINTS), 0.5 * np.ones(N_JOINTS), "velocity"
    )
    position = VelocityBounds(
        -0.3 * np.ones(N_JOINTS), 0.25 * np.ones(N_JOINTS), "position_derived"
    )
    acceleration = VelocityBounds(
        -0.08 * np.ones(N_JOINTS), 0.07 * np.ones(N_JOINTS), "acceleration_derived"
    )

    result = _solve(
        right_j,
        target,
        left_j,
        target,
        bounds=velocity,
        position_derived_bounds=position,
        acceleration_derived_bounds=acceleration,
    )

    assert result.success, result.reasons
    for supplied in (velocity, position, acceleration):
        assert np.all(result.qdot >= supplied.lower - 1.0e-12)
        assert np.all(result.qdot <= supplied.upper + 1.0e-12)
    assert result.diagnostics.bound_labels == (
        "velocity",
        "position_derived",
        "acceleration_derived",
    )
    assert result.diagnostics.active_upper


def test_inconsistent_box_intersection_fails_closed() -> None:
    left_j, right_j = _independent_hands()
    velocity = VelocityBounds(
        -np.ones(N_JOINTS), np.zeros(N_JOINTS), "velocity"
    )
    acceleration = VelocityBounds(
        0.1 * np.ones(N_JOINTS), 0.2 * np.ones(N_JOINTS), "acceleration_derived"
    )

    result = _solve(
        right_j,
        np.zeros(6),
        left_j,
        np.zeros(6),
        bounds=velocity,
        acceleration_derived_bounds=acceleration,
    )

    assert not result.success
    assert result.qdot is None
    assert result.reasons == ("inconsistent_velocity_bounds",)
    assert result.diagnostics.termination == "infeasible_bounds"


@pytest.mark.parametrize(
    "mutation",
    [
        "nan_jacobian",
        "wrong_twist",
        "wrong_previous",
        "wrong_bounds",
        "wrong_equality",
    ],
)
def test_malformed_inputs_fail_closed(mutation: str) -> None:
    left_j, right_j = _independent_hands()
    right_v = np.zeros(6)
    previous = np.zeros(N_JOINTS)
    bounds = WIDE_BOUNDS
    rigid = None
    if mutation == "nan_jacobian":
        right_j[0, 0] = np.nan
    elif mutation == "wrong_twist":
        right_v = np.zeros(5)
    elif mutation == "wrong_previous":
        previous = np.zeros(13)
    elif mutation == "wrong_bounds":
        bounds = VelocityBounds(-np.ones(13), np.ones(13))
    else:
        rigid = RigidRelativeConstraint(np.ones((2, 13)), np.zeros(2))

    result = solve_bimanual_movel(
        right_j,
        right_v,
        left_j,
        np.zeros(6),
        previous,
        bounds,
        rigid_relative_constraint=rigid,
    )

    assert not result.success
    assert result.qdot is None
    assert result.reasons == ("invalid_input",)


def test_result_and_input_arrays_do_not_alias_callers() -> None:
    left_j, right_j = _independent_hands()
    lower = -np.ones(N_JOINTS)
    bounds = VelocityBounds(lower, np.ones(N_JOINTS))
    lower[:] = 4.0
    result = _solve(right_j, np.zeros(6), left_j, np.zeros(6), bounds=bounds)

    assert result.success
    assert np.all(bounds.lower == -1.0)
    with pytest.raises(ValueError):
        result.qdot[0] = 2.0
    with pytest.raises(ValueError):
        result.diagnostics.effective_lower[0] = 2.0


def test_weight_contract_requires_right_leader_to_be_higher() -> None:
    with pytest.raises(ValueError):
        BimanualMoveLConfig(right_leader_weight=10.0, left_follower_weight=10.0)


def test_linear_inequalities_coexist_with_boxes_and_exact_equality() -> None:
    left_j = np.zeros((6, N_JOINTS))
    right_j = np.zeros((6, N_JOINTS))
    right_j[0, 0] = 1.0
    right_j[0, 1] = 1.0
    equality = np.zeros((1, N_JOINTS))
    equality[0, 0] = 1.0
    equality[0, 1] = -1.0
    rigid = RigidRelativeConstraint(equality, np.zeros(1))
    matrix = np.zeros((2, N_JOINTS))
    matrix[0, 0] = 1.0
    matrix[1, :2] = 1.0
    constraints = LinearVelocityConstraints(
        matrix,
        np.array([0.05, -np.inf]),
        np.array([np.inf, 0.12]),
        "fixture",
    )
    target = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])

    result = _solve(
        right_j,
        target,
        left_j,
        np.zeros(6),
        rigid_relative_constraint=rigid,
        linear_velocity_constraints=(constraints,),
    )

    assert result.success, result.reasons
    np.testing.assert_allclose(result.qdot[:2], [0.06, 0.06], atol=1.0e-9)
    assert abs(equality @ result.qdot) <= 1.0e-9
    values = matrix @ result.qdot
    assert np.all(values >= constraints.lower - 1.0e-10)
    assert np.all(values <= constraints.upper + 1.0e-10)
    assert result.diagnostics.linear_inequality_max_violation == 0.0
    assert "fixture:upper[1]" in result.diagnostics.active_linear_constraints


def test_equality_and_linear_inequality_conflict_fails_closed() -> None:
    left_j, right_j = _independent_hands()
    row = np.zeros((1, N_JOINTS))
    row[0, 0] = 1.0
    rigid = RigidRelativeConstraint(row, np.zeros(1))
    constraint = LinearVelocityConstraints(
        row, np.array([0.1]), np.array([np.inf]), "conflict"
    )

    result = _solve(
        right_j,
        np.zeros(6),
        left_j,
        np.zeros(6),
        rigid_relative_constraint=rigid,
        linear_velocity_constraints=(constraint,),
    )

    assert not result.success
    assert result.qdot is None
    assert result.reasons == ("linear_velocity_constraints_infeasible",)
    assert result.diagnostics.termination == "infeasible_linear_inequality"


def test_malformed_linear_constraint_fails_closed() -> None:
    left_j, right_j = _independent_hands()
    wrong_width = LinearVelocityConstraints(
        np.ones((1, N_JOINTS - 1)), np.zeros(1), np.ones(1)
    )

    result = _solve(
        right_j,
        np.zeros(6),
        left_j,
        np.zeros(6),
        linear_velocity_constraints=(wrong_width,),
    )

    assert not result.success
    assert result.qdot is None
    assert result.reasons == ("invalid_input",)
