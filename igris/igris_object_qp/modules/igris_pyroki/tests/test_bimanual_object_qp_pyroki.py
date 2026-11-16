from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from igris_pyroki.bimanual_movel_pyroki import (
    BimanualMoveLLinearization,
    BimanualMoveLPyroki,
    spatial_rotation_error,
)
from igris_pyroki.bimanual_object_qp_pyroki import (
    BimanualObjectRelationLinearization,
    linearize_bimanual_object_relations,
    spatial_object_twist_map,
)
from igris_pyroki.bimanual_virtual_object import (
    compose_pose_wxyz_xyz,
    invert_pose_wxyz_xyz,
    normalize_pose_wxyz_xyz,
    quaternion_multiply_wxyz,
)


IDENTITY_QUATERNION = np.asarray([1.0, 0.0, 0.0, 0.0])


def _axis_angle_wxyz(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(
        ([np.cos(0.5 * angle)], axis * np.sin(0.5 * angle))
    )


def _synthetic_linearization(
    hands: np.ndarray | None = None,
) -> BimanualMoveLLinearization:
    if hands is None:
        hands = np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0, -0.3, 0.2, 0.4],
                [1.0, 0.0, 0.0, 0.0, 0.4, -0.1, 0.5],
            ]
        )
    return BimanualMoveLLinearization(
        hands_wxyz_xyz=hands,
        left_jacobian=np.arange(84, dtype=np.float64).reshape(6, 14) / 100.0,
        right_jacobian=-np.arange(84, dtype=np.float64).reshape(6, 14) / 70.0,
        distances=np.asarray([0.08, 0.12]),
        distance_gradients=np.arange(28, dtype=np.float64).reshape(2, 14) / 90.0,
        pair_labels=("left_pair", "right_pair"),
    )


@pytest.fixture(scope="module")
def real_pyroki_linearization() -> BimanualMoveLLinearization:
    adapter = BimanualMoveLPyroki()
    q_sdk = adapter.ik.default_configuration().q_sdk
    adapter.warmup(q_sdk)
    return adapter.linearize(q_sdk)


def test_literal_attachment_offsets_produce_exact_spatial_twist_maps() -> None:
    object_pose = np.asarray([1.0, 0.0, 0.0, 0.0, 0.5, -0.2, 0.1])
    attachments = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0, 0.25, 0.5, -0.125],
            [1.0, 0.0, 0.0, 0.0, -0.25, 0.125, 0.5],
        ]
    )
    result = linearize_bimanual_object_relations(
        _synthetic_linearization(), object_pose, attachments, 2.0, 3.0
    )

    for relation_map, offset in zip(
        (result.left_object_map, result.right_object_map),
        attachments[:, 4:],
        strict=True,
    ):
        rx, ry, rz = offset
        skew = np.asarray(
            [[0.0, -rz, ry], [rz, 0.0, -rx], [-ry, rx, 0.0]]
        )
        expected = np.block(
            [[np.eye(3), -skew], [np.zeros((3, 3)), np.eye(3)]]
        )
        np.testing.assert_array_equal(relation_map, expected)
        for axis in range(3):
            omega = np.eye(3)[axis]
            twist = np.concatenate((np.zeros(3), omega))
            np.testing.assert_allclose(
                relation_map[:3] @ twist,
                np.cross(omega, offset),
                atol=0.0,
                rtol=0.0,
            )


def test_object_maps_match_central_difference_for_asymmetric_attachments() -> None:
    object_pose = np.concatenate(
        (
            _axis_angle_wxyz(np.asarray([1.0, -2.0, 0.5]), 0.47),
            np.asarray([0.35, -0.22, 0.61]),
        )
    )
    attachments = np.asarray(
        [
            [*_axis_angle_wxyz(np.asarray([0.0, 1.0, 1.0]), -0.31), 0.16, 0.09, -0.07],
            [*_axis_angle_wxyz(np.asarray([1.0, 1.0, 0.0]), 0.28), -0.12, 0.04, 0.19],
        ]
    )
    result = linearize_bimanual_object_relations(
        _synthetic_linearization(), object_pose, attachments, 1.0, 1.0
    )
    epsilon = 1.0e-6

    for hand, analytic in enumerate(
        (result.left_object_map, result.right_object_map)
    ):
        finite_difference = np.empty((6, 6), dtype=np.float64)
        for coordinate in range(6):
            plus_object = object_pose.copy()
            minus_object = object_pose.copy()
            if coordinate < 3:
                plus_object[4 + coordinate] += epsilon
                minus_object[4 + coordinate] -= epsilon
            else:
                axis = np.eye(3)[coordinate - 3]
                plus_object[:4] = quaternion_multiply_wxyz(
                    _axis_angle_wxyz(axis, epsilon), object_pose[:4]
                )
                minus_object[:4] = quaternion_multiply_wxyz(
                    _axis_angle_wxyz(axis, -epsilon), object_pose[:4]
                )
            plus_hand = compose_pose_wxyz_xyz(plus_object, attachments[hand])
            minus_hand = compose_pose_wxyz_xyz(minus_object, attachments[hand])
            finite_difference[:3, coordinate] = (
                plus_hand[4:] - minus_hand[4:]
            ) / (2.0 * epsilon)
            finite_difference[3:, coordinate] = spatial_rotation_error(
                plus_hand[:4], minus_hand[:4]
            ) / (2.0 * epsilon)

        np.testing.assert_allclose(
            analytic, finite_difference, atol=1.5e-10, rtol=2.0e-9
        )


def test_relation_offsets_have_correction_sign_zero_and_quaternion_invariance() -> None:
    object_pose = np.asarray([1.0, 0.0, 0.0, 0.0, 0.1, -0.2, 0.3])
    desired_angle = 0.24
    desired_quaternion = _axis_angle_wxyz(np.asarray([0.0, 0.0, 1.0]), desired_angle)
    attachments = np.asarray(
        [
            [*desired_quaternion, 0.2, 0.1, -0.1],
            [*desired_quaternion, -0.3, 0.05, 0.2],
        ]
    )
    desired_hands = np.stack(
        [compose_pose_wxyz_xyz(object_pose, attachment) for attachment in attachments]
    )
    current_hands = desired_hands.copy()
    current_hands[0, 4:] -= np.asarray([0.02, -0.03, 0.04])
    current_hands[1, 4:] -= np.asarray([-0.05, 0.01, 0.02])
    current_hands[:, :4] = IDENTITY_QUATERNION

    result = linearize_bimanual_object_relations(
        _synthetic_linearization(current_hands),
        object_pose,
        attachments,
        translation_gain=2.5,
        rotation_gain=3.0,
    )
    np.testing.assert_allclose(
        result.left_relation_offset[:3], 2.5 * np.asarray([0.02, -0.03, 0.04])
    )
    np.testing.assert_allclose(
        result.right_relation_offset[:3], 2.5 * np.asarray([-0.05, 0.01, 0.02])
    )
    for offset in (result.left_relation_offset, result.right_relation_offset):
        np.testing.assert_allclose(offset[3:], [0.0, 0.0, 3.0 * desired_angle])

    at_target = linearize_bimanual_object_relations(
        _synthetic_linearization(desired_hands), object_pose, attachments, 2.5, 3.0
    )
    np.testing.assert_allclose(at_target.left_relation_offset, np.zeros(6), atol=1.0e-14)
    np.testing.assert_allclose(at_target.right_relation_offset, np.zeros(6), atol=1.0e-14)

    sign_flipped_hands = current_hands.copy()
    sign_flipped_hands[:, :4] *= -1.0
    sign_flipped_object = object_pose.copy()
    sign_flipped_object[:4] *= -1.0
    sign_flipped_attachments = attachments.copy()
    sign_flipped_attachments[:, :4] *= -1.0
    sign_flipped = linearize_bimanual_object_relations(
        _synthetic_linearization(sign_flipped_hands),
        sign_flipped_object,
        sign_flipped_attachments,
        2.5,
        3.0,
    )
    np.testing.assert_allclose(sign_flipped.desired_hands_wxyz_xyz, desired_hands)
    np.testing.assert_allclose(sign_flipped.left_relation_offset, result.left_relation_offset)
    np.testing.assert_allclose(sign_flipped.right_relation_offset, result.right_relation_offset)


def test_real_pyroki_rows_are_preserved_exactly_without_aliasing(
    real_pyroki_linearization: BimanualMoveLLinearization,
) -> None:
    source = real_pyroki_linearization
    object_pose = source.right_wxyz_xyz.copy()
    object_pose[4] += 0.1
    inverse_object = invert_pose_wxyz_xyz(object_pose)
    attachments = np.stack(
        [
            compose_pose_wxyz_xyz(inverse_object, source.left_wxyz_xyz),
            compose_pose_wxyz_xyz(inverse_object, source.right_wxyz_xyz),
        ]
    )
    result = linearize_bimanual_object_relations(
        source, object_pose, attachments, 4.0, 3.0
    )

    assert isinstance(result, BimanualObjectRelationLinearization)
    assert result.distances.shape == (156,)
    assert result.distance_gradients.shape == (156, 14)
    assert len(result.pair_labels) == 156
    for propagated, original in (
        (result.left_jacobian, source.left_jacobian),
        (result.right_jacobian, source.right_jacobian),
        (result.distances, source.distances),
        (result.distance_gradients, source.distance_gradients),
    ):
        np.testing.assert_array_equal(propagated, original)
        assert not np.shares_memory(propagated, original)
        assert not propagated.flags.writeable
    assert result.pair_labels == source.pair_labels
    assert not result.current_hands_wxyz_xyz.flags.writeable
    assert not result.desired_hands_wxyz_xyz.flags.writeable
    assert not result.left_object_map.flags.writeable
    assert not result.right_object_map.flags.writeable
    assert not result.left_relation_offset.flags.writeable
    assert not result.right_relation_offset.flags.writeable


@pytest.mark.parametrize(
    ("linearization", "object_pose", "attachments", "translation_gain", "rotation_gain", "match"),
    [
        (object(), [1, 0, 0, 0, 0, 0, 0], np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1)), 1.0, 1.0, "linearization"),
        (None, [0, 0, 0, 0, 0, 0, 0], np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1)), 1.0, 1.0, "T_W_O"),
        (None, [1, 0, 0, 0, np.nan, 0, 0], np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1)), 1.0, 1.0, "T_W_O"),
        (None, [1, 0, 0, 0, 0, 0, 0], np.ones((2, 6)), 1.0, 1.0, "attachments"),
        (None, [1, 0, 0, 0, 0, 0, 0], np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1)), -1.0, 1.0, "translation_gain"),
        (None, [1, 0, 0, 0, 0, 0, 0], np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1)), 1.0, np.inf, "rotation_gain"),
        (None, [1, 0, 0, 0, 0, 0, 0], np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1)), True, 1.0, "translation_gain"),
    ],
)
def test_invalid_inputs_fail_clearly(
    linearization: object,
    object_pose: object,
    attachments: object,
    translation_gain: object,
    rotation_gain: object,
    match: str,
) -> None:
    if linearization is None:
        linearization = _synthetic_linearization()
    with pytest.raises((TypeError, ValueError), match=match):
        linearize_bimanual_object_relations(
            linearization,
            object_pose,
            attachments,
            translation_gain,
            rotation_gain,
        )


def test_current_hand_pose_validation_is_not_trusted_to_upstream_container() -> None:
    hands = _synthetic_linearization().hands_wxyz_xyz.copy()
    hands[0, :4] = 0.0
    malformed = _synthetic_linearization(hands)
    with pytest.raises(ValueError, match="current_hands_wxyz_xyz"):
        linearize_bimanual_object_relations(
            malformed,
            [1, 0, 0, 0, 0, 0, 0],
            np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1)),
            1.0,
            1.0,
        )


def test_spatial_object_twist_map_rejects_invalid_offsets() -> None:
    for invalid in ([1.0, 2.0], [1.0, np.nan, 3.0], "bad"):
        with pytest.raises(ValueError, match="r"):
            spatial_object_twist_map(invalid)
