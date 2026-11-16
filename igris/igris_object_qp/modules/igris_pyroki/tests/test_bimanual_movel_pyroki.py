from __future__ import annotations

import numpy as np
import pytest

from igris_pyroki.constants import ARM_SDK_INDICES
from igris_pyroki.assets import DEFAULT_HAND_Q
from igris_pyroki.bimanual_movel_pyroki import (
    BimanualMoveLPyroki,
    spatial_rotation_error,
)


@pytest.fixture(scope="module")
def adapter() -> BimanualMoveLPyroki:
    value = BimanualMoveLPyroki()
    value.warmup(value.ik.default_configuration().q_sdk)
    return value


def test_shapes_finiteness_and_stable_complete_pair_labels(
    adapter: BimanualMoveLPyroki,
) -> None:
    q_sdk = adapter.ik.default_configuration().q_sdk
    first = adapter.linearize(q_sdk)
    second = adapter.linearize(q_sdk)

    assert first.hands_wxyz_xyz.shape == (2, 7)
    assert first.left_jacobian.shape == (6, 14)
    assert first.right_jacobian.shape == (6, 14)
    assert first.distances.shape == (156,)
    assert first.distance_gradients.shape == (156, 14)
    assert np.isfinite(first.hands_wxyz_xyz).all()
    assert np.isfinite(first.left_jacobian).all()
    assert np.isfinite(first.right_jacobian).all()
    assert np.isfinite(first.distances).all()
    assert np.isfinite(first.distance_gradients).all()
    assert first.pair_labels == second.pair_labels == adapter.pair_labels
    assert len(set(first.pair_labels)) == 156
    assert all("sphere[" in label and "<->" in label for label in first.pair_labels)


def test_hand_translation_and_spatial_rotation_jacobians_match_central_difference(
    adapter: BimanualMoveLPyroki,
) -> None:
    q_sdk = adapter.ik.default_configuration().q_sdk.copy()
    analytic = adapter.linearize(q_sdk)
    epsilon = 2.0e-3

    for local_joint in (0, 2, 5, 7, 9, 13):
        plus = q_sdk.copy()
        minus = q_sdk.copy()
        plus[ARM_SDK_INDICES[local_joint]] += epsilon
        minus[ARM_SDK_INDICES[local_joint]] -= epsilon
        hands_plus = adapter.hand_poses(plus)
        hands_minus = adapter.hand_poses(minus)
        for hand, jacobian in enumerate(
            (analytic.left_jacobian, analytic.right_jacobian)
        ):
            translation_fd = (hands_plus[hand, 4:] - hands_minus[hand, 4:]) / (
                2.0 * epsilon
            )
            rotation_fd = spatial_rotation_error(
                hands_plus[hand, :4], hands_minus[hand, :4]
            ) / (2.0 * epsilon)
            np.testing.assert_allclose(
                jacobian[:3, local_joint], translation_fd, atol=3.0e-5, rtol=3.0e-4
            )
            np.testing.assert_allclose(
                jacobian[3:, local_joint], rotation_fd, atol=7.0e-5, rtol=5.0e-4
            )


def test_every_distance_gradient_matches_central_difference(
    adapter: BimanualMoveLPyroki,
) -> None:
    q_sdk = adapter.ik.default_configuration().q_sdk.copy()
    analytic = adapter.linearize(q_sdk)
    epsilon = 2.0e-3

    for local_joint in range(14):
        plus = q_sdk.copy()
        minus = q_sdk.copy()
        plus[ARM_SDK_INDICES[local_joint]] += epsilon
        minus[ARM_SDK_INDICES[local_joint]] -= epsilon
        distance_plus = adapter.linearize(plus).distances
        distance_minus = adapter.linearize(minus).distances
        finite_difference = (distance_plus - distance_minus) / (2.0 * epsilon)
        np.testing.assert_allclose(
            analytic.distance_gradients[:, local_joint],
            finite_difference,
            atol=8.0e-5,
            rtol=8.0e-4,
        )


def test_rotation_error_sign_and_quaternion_hemisphere() -> None:
    angle = 0.03
    target = np.asarray([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])
    current = np.asarray([1.0, 0.0, 0.0, 0.0])

    np.testing.assert_allclose(
        spatial_rotation_error(target, current), [0.0, 0.0, angle], atol=1.0e-12
    )
    np.testing.assert_allclose(
        spatial_rotation_error(-target, current), [0.0, 0.0, angle], atol=1.0e-12
    )
    np.testing.assert_allclose(
        spatial_rotation_error(current, target), [0.0, 0.0, -angle], atol=1.0e-12
    )


def test_configured_hand_pose_is_preserved_in_full_pyroki_conversion() -> None:
    hand_q = np.asarray(DEFAULT_HAND_Q, dtype=np.float64).copy()
    hand_q[[2, 6]] = np.deg2rad(40.0)
    configured = BimanualMoveLPyroki(hand_q=hand_q)

    q_pyroki = configured.to_pyroki(configured.ik.default_configuration().q_sdk)

    np.testing.assert_allclose(
        q_pyroki[configured.ik.mapping.hand_to_pyroki_indices], hand_q
    )
    assert not q_pyroki.flags.writeable
