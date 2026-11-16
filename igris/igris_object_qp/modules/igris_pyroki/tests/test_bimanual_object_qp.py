from __future__ import annotations

import numpy as np
import pytest

from igris_pyroki.bimanual_movel import LinearVelocityConstraints, VelocityBounds
from igris_pyroki.bimanual_object_qp import (
    BimanualObjectQPConfig,
    solve_bimanual_object_qp,
)


def _independent_hand_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left = np.zeros((6, 12), dtype=np.float64)
    right = np.zeros((6, 12), dtype=np.float64)
    left[:, :6] = np.eye(6)
    right[:, 6:] = np.eye(6)
    return left, right, np.eye(6)


def _solve(
    left: np.ndarray,
    right: np.ndarray,
    object_map: np.ndarray,
    desired: np.ndarray,
    bounds: VelocityBounds,
    **kwargs: object,
):
    return solve_bimanual_object_qp(
        left,
        right,
        object_map,
        object_map,
        np.zeros(6),
        np.zeros(6),
        desired,
        np.zeros(left.shape[1]),
        np.zeros(6),
        bounds,
        **kwargs,
    )



def test_tracking_joint_effort_damps_weak_mode_without_losing_attachments():
    left, right, object_map = _independent_hand_fixture()
    left[0, 0] = right[0, 6] = .001
    desired = np.array([.02, 0., 0., 0., 0., 0.])
    bounds = VelocityBounds.symmetric(np.full(12, 30.))
    baseline = _solve(left, right, object_map, desired, bounds)
    damped = _solve(left, right, object_map, desired, bounds,
        config=BimanualObjectQPConfig(tracking_qdot_damping_weight=.001))
    assert baseline.success and damped.success
    assert np.linalg.norm(damped.qdot) < .01 * np.linalg.norm(baseline.qdot)
    np.testing.assert_allclose(damped.attachment_residuals, 0., atol=1e-10)
    assert damped.diagnostics.priority_preservation_error < 1e-9


def test_tracking_joint_continuity_resists_reversal_without_losing_attachments():
    left, right, object_map = _independent_hand_fixture()
    def run(weight):
        return solve_bimanual_object_qp(
            left, right, object_map, object_map, np.zeros(6), np.zeros(6),
            -np.ones(6), np.ones(12), np.zeros(6),
            VelocityBounds.symmetric(np.full(12, 2.)),
            config=BimanualObjectQPConfig(tracking_qdot_continuity_weight=weight),
        )
    baseline, smooth = run(0.), run(10.)
    assert baseline.success and smooth.success
    assert np.linalg.norm(smooth.qdot - 1.) < np.linalg.norm(baseline.qdot - 1.)
    np.testing.assert_allclose(smooth.attachment_residuals, 0., atol=1e-10)

def test_one_common_object_twist_drives_independent_hands_symmetrically() -> None:
    left, right, object_map = _independent_hand_fixture()
    desired = np.asarray([0.20, -0.10, 0.05, 0.30, 0.0, -0.20])

    result = _solve(
        left,
        right,
        object_map,
        desired,
        VelocityBounds.symmetric(np.ones(12)),
        config=BimanualObjectQPConfig(
            object_damping_weight=1.0e-12,
            object_continuity_weight=0.0,
        ),
    )

    assert result.success
    np.testing.assert_allclose(result.object_twist, desired, atol=1.0e-10)
    np.testing.assert_allclose(result.qdot[:6], desired, atol=1.0e-10)
    np.testing.assert_allclose(result.qdot[6:], desired, atol=1.0e-10)
    np.testing.assert_allclose(result.attachment_residuals, 0.0, atol=1.0e-10)


def test_lower_priority_object_request_cannot_worsen_level_one_residual() -> None:
    left = np.eye(6)
    right = np.eye(6)
    object_map = np.eye(6)
    fixed = VelocityBounds(np.zeros(6), np.zeros(6), "fixed")
    left_offset = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    right_offset = -left_offset

    neutral = solve_bimanual_object_qp(
        left,
        right,
        object_map,
        object_map,
        left_offset,
        right_offset,
        np.zeros(6),
        np.zeros(6),
        np.zeros(6),
        fixed,
    )
    conflicting = solve_bimanual_object_qp(
        left,
        right,
        object_map,
        object_map,
        left_offset,
        right_offset,
        np.full(6, 10.0),
        np.zeros(6),
        np.zeros(6),
        fixed,
    )

    assert neutral.success and conflicting.success
    np.testing.assert_allclose(
        conflicting.attachment_residuals, neutral.attachment_residuals, atol=1.0e-10
    )
    assert conflicting.diagnostics.priority_preservation_error <= 1.0e-10


def test_right_imu_effort_softly_changes_feasible_common_angular_motion() -> None:
    jacobian = np.eye(6)
    bounds = VelocityBounds.symmetric(np.ones(6))
    without_imu = _solve(jacobian, jacobian, np.eye(6), np.zeros(6), bounds)
    with_imu = _solve(
        jacobian,
        jacobian,
        np.eye(6),
        np.zeros(6),
        bounds,
        right_imu_angular_velocity=np.asarray([0.0, 0.0, 1.0]),
    )

    assert without_imu.success and with_imu.success
    assert with_imu.object_twist[5] > without_imu.object_twist[5] + 0.1
    assert with_imu.object_twist[5] < 1.0
    np.testing.assert_allclose(with_imu.attachment_residuals, 0.0, atol=1.0e-10)
    assert with_imu.diagnostics.imu_effort_residual_norm is not None


def test_previous_object_twist_changes_level_two_motion_without_level_one_loss() -> None:
    jacobian = np.eye(6)
    config = BimanualObjectQPConfig(
        object_reference_weight=1.0,
        object_damping_weight=1.0,
        object_continuity_weight=2.0,
    )

    def run(previous_object: np.ndarray):
        return solve_bimanual_object_qp(
            jacobian,
            jacobian,
            np.eye(6),
            np.eye(6),
            np.zeros(6),
            np.zeros(6),
            np.zeros(6),
            np.zeros(6),
            previous_object,
            VelocityBounds.symmetric(np.ones(6)),
            config=config,
        )

    stationary = run(np.zeros(6))
    previous = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    smoothed = run(previous)

    assert stationary.success and smoothed.success
    assert stationary.object_twist[0] == pytest.approx(0.0, abs=1.0e-12)
    assert smoothed.object_twist[0] == pytest.approx(0.5, abs=1.0e-10)
    np.testing.assert_allclose(
        smoothed.attachment_residuals, stationary.attachment_residuals, atol=1.0e-10
    )
    assert smoothed.diagnostics.object_continuity_residual_norm == pytest.approx(0.5)


def test_nonidentity_object_maps_drive_literal_independent_hand_twists() -> None:
    left, right, _ = _independent_hand_fixture()
    left_map = np.diag([1.0, 2.0, 0.5, -1.0, 1.5, 0.25])
    right_map = np.asarray(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        ]
    )
    desired = np.asarray([0.2, -0.1, 0.3, -0.2, 0.1, 0.4])
    result = solve_bimanual_object_qp(
        left,
        right,
        left_map,
        right_map,
        np.zeros(6),
        np.zeros(6),
        desired,
        np.zeros(12),
        np.zeros(6),
        VelocityBounds.symmetric(np.full(12, 5.0)),
        config=BimanualObjectQPConfig(
            object_damping_weight=1.0e-12,
            object_continuity_weight=0.0,
        ),
    )

    assert result.success
    np.testing.assert_allclose(result.qdot[:6], left_map @ result.object_twist, atol=1.0e-10)
    np.testing.assert_allclose(result.qdot[6:], right_map @ result.object_twist, atol=1.0e-10)
    np.testing.assert_allclose(result.object_twist, desired, atol=1.0e-10)


def test_rank_deficient_relations_preserve_signed_level_one_residual_at_hard_face() -> None:
    jacobian = np.zeros((6, 2))
    jacobian[0, 0] = 1.0
    object_map = np.zeros((6, 6))
    object_map[0, 0] = 1.0
    left_offset = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    right_offset = -left_offset
    hard_row = np.asarray([[1.0, 0.0]])
    hard = LinearVelocityConstraints(
        hard_row, np.asarray([-np.inf]), np.asarray([0.0]), "active_face"
    )

    def run(reference_x: float):
        desired = np.asarray([reference_x, 0.0, 0.0, 0.0, 0.0, 0.0])
        return solve_bimanual_object_qp(
            jacobian,
            jacobian,
            object_map,
            object_map,
            left_offset,
            right_offset,
            desired,
            np.zeros(2),
            np.zeros(6),
            VelocityBounds.symmetric(np.ones(2)),
            linear_velocity_constraints=(hard,),
        )

    first = run(1.0)
    second = run(2.0)

    assert first.success and second.success
    np.testing.assert_allclose(first.attachment_residuals, second.attachment_residuals, atol=1.0e-10)
    np.testing.assert_allclose(first.attachment_residuals[:, 0], [-1.0, 1.0], atol=1.0e-10)
    assert first.diagnostics.hard_max_violation == 0.0
    assert second.diagnostics.hard_max_violation == 0.0
    assert first.diagnostics.priority_preservation_error <= 1.0e-10
    assert second.diagnostics.priority_preservation_error <= 1.0e-10


def test_all_qdot_boxes_and_collision_inequality_remain_hard() -> None:
    jacobian = np.eye(6)
    desired = np.full(6, 0.9)
    collision_matrix = np.zeros((1, 6))
    collision_matrix[0, 0] = 1.0
    collision = LinearVelocityConstraints(
        collision_matrix, np.asarray([-np.inf]), np.asarray([0.10]), "collision"
    )

    result = _solve(
        jacobian,
        jacobian,
        np.eye(6),
        desired,
        VelocityBounds.symmetric(np.full(6, 0.8), label="velocity"),
        position_derived_bounds=VelocityBounds(
            np.full(6, -0.7), np.asarray([0.7, 0.5, 0.7, 0.7, 0.7, 0.7]), "position"
        ),
        acceleration_derived_bounds=VelocityBounds(
            np.full(6, -0.6), np.asarray([0.6, 0.6, 0.2, 0.6, 0.6, 0.6]), "acceleration"
        ),
        additional_bounds=(VelocityBounds.symmetric(np.full(6, 0.55), label="additional"),),
        linear_velocity_constraints=(collision,),
    )

    assert result.success
    np.testing.assert_allclose(result.qdot[:3], [0.10, 0.50, 0.20], atol=1.0e-9)
    assert np.max(np.abs(result.qdot)) <= 0.55 + 1.0e-10
    assert result.diagnostics.hard_max_violation <= 1.0e-10
    np.testing.assert_allclose(result.attachment_residuals, 0.0, atol=1.0e-9)


def test_contradictory_hard_constraints_fail_closed() -> None:
    jacobian = np.eye(6)
    row = np.zeros((1, 6))
    row[0, 0] = 1.0
    contradictory = LinearVelocityConstraints(
        row, np.asarray([0.5]), np.asarray([0.4]), "contradictory"
    )

    result = _solve(
        jacobian,
        jacobian,
        np.eye(6),
        np.zeros(6),
        VelocityBounds.symmetric(np.ones(6)),
        linear_velocity_constraints=(contradictory,),
    )

    assert not result.success
    assert result.qdot is None and result.object_twist is None
    assert "hard_constraints_infeasible" in result.reasons


@pytest.mark.parametrize(
    "field,value",
    [
        ("left_jacobian", np.full((6, 6), np.nan)),
        ("right_object_map", np.eye(5)),
        ("desired_object_twist", np.zeros(5)),
    ],
)
def test_malformed_or_nonfinite_inputs_fail_closed(field: str, value: np.ndarray) -> None:
    arguments = {
        "left_jacobian": np.eye(6),
        "right_jacobian": np.eye(6),
        "left_object_map": np.eye(6),
        "right_object_map": np.eye(6),
        "left_relation_offset": np.zeros(6),
        "right_relation_offset": np.zeros(6),
        "desired_object_twist": np.zeros(6),
        "previous_qdot": np.zeros(6),
        "previous_object_twist": np.zeros(6),
        "velocity_bounds": VelocityBounds.symmetric(np.ones(6)),
    }
    arguments[field] = value

    result = solve_bimanual_object_qp(**arguments)

    assert not result.success
    assert result.qdot is None and result.object_twist is None
    assert result.reasons == ("invalid_input",)


def test_repeated_stationary_inputs_are_deterministic_and_non_alternating() -> None:
    jacobian = np.eye(6)
    config = BimanualObjectQPConfig()
    outputs = []
    for _ in range(12):
        result = _solve(
            jacobian,
            jacobian,
            np.eye(6),
            np.zeros(6),
            VelocityBounds.symmetric(np.ones(6)),
            config=config,
        )
        assert result.success
        outputs.append(np.concatenate((result.qdot, result.object_twist)))

    values = np.asarray(outputs)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(np.diff(values, axis=0), 0.0, atol=1.0e-12)
