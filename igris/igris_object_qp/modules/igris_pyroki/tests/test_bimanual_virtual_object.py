from __future__ import annotations

import math

import numpy as np
import pytest

from igris_pyroki.bimanual_virtual_object import (
    BimanualVirtualObject,
    SideGraspConfig,
    VirtualObjectMode,
    compose_pose_wxyz_xyz,
    invert_pose_wxyz_xyz,
    normalize_pose_wxyz_xyz,
    rebase_captured_virtual_object,
    side_grasp_attachments,
)


def _pose(
    translation: tuple[float, float, float],
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    return np.asarray([*quaternion, *translation], dtype=np.float64)


def _hands(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack((left, right))


def test_transform_composition_and_inversion_follow_T_A_B_convention() -> None:
    half = math.sqrt(0.5)
    T_W_A = _pose((1.0, 2.0, 3.0), (half, 0.0, 0.0, half))
    T_A_B = _pose((0.4, 0.0, 0.0))

    T_W_B = compose_pose_wxyz_xyz(T_W_A, T_A_B)

    np.testing.assert_allclose(T_W_B[4:], [1.0, 2.4, 3.0], atol=1.0e-15)
    identity = compose_pose_wxyz_xyz(T_W_B, invert_pose_wxyz_xyz(T_W_B))
    np.testing.assert_allclose(identity, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1.0e-15)


def test_quaternion_sign_is_invariant_and_nonunit_input_is_normalized() -> None:
    pose = _pose((0.1, 0.2, 0.3), (1.8, 0.2, -0.4, 0.6))
    flipped = pose.copy()
    flipped[:4] *= -1.0

    np.testing.assert_allclose(
        normalize_pose_wxyz_xyz(pose), normalize_pose_wxyz_xyz(flipped), atol=1.0e-15
    )


def test_exact_pi_quaternion_antipodes_choose_one_deterministic_hemisphere() -> None:
    positive = _pose((0.1, 0.2, 0.3), (0.0, 1.0, 0.0, 0.0))
    negative = _pose((0.1, 0.2, 0.3), (0.0, -1.0, 0.0, 0.0))

    np.testing.assert_allclose(
        normalize_pose_wxyz_xyz(positive),
        normalize_pose_wxyz_xyz(negative),
        atol=1.0e-15,
    )


@pytest.mark.parametrize("offset", [0.08, 0.10, 0.12])
def test_right_object_offset_is_a_gauge_for_reconstructed_hand_targets(offset: float) -> None:
    initial = _hands(_pose((0.4, 0.2, 0.8)), _pose((0.4, -0.2, 0.8)))
    moved = _hands(_pose((9.0, 9.0, 9.0)), _pose((0.5, -0.1, 0.9)))
    virtual_object = BimanualVirtualObject(_pose((0.0, 0.0, offset)))
    virtual_object.update(initial, VirtualObjectMode.CAPTURE)

    result = virtual_object.update(moved, VirtualObjectMode.CAPTURED)

    expected_left = _pose((0.5, 0.3, 0.9))
    np.testing.assert_allclose(result.targets_wxyz_xyz[0], expected_left, atol=1.0e-15)
    np.testing.assert_allclose(result.targets_wxyz_xyz[1], moved[1], atol=1.0e-15)


def test_capture_is_continuous_and_records_both_attachments() -> None:
    hands = _hands(_pose((0.3, 0.25, 0.9)), _pose((0.3, -0.25, 0.9)))
    virtual_object = BimanualVirtualObject(_pose((0.0, 0.0, 0.10)))

    result = virtual_object.update(hands, VirtualObjectMode.CAPTURE)

    assert result.mode is VirtualObjectMode.CAPTURE
    assert result.captured and result.capture_occurred
    assert result.T_W_O is not None
    assert result.attachments_O_left_right is not None
    np.testing.assert_allclose(result.targets_wxyz_xyz, hands, atol=1.0e-15)


def test_hold_freezes_targets_and_does_not_mutate_attachments() -> None:
    initial = _hands(_pose((0.3, 0.2, 0.8)), _pose((0.3, -0.2, 0.8)))
    moved = _hands(_pose((0.0, 0.0, 0.0)), _pose((0.4, -0.1, 0.9)))
    ignored = _hands(_pose((8.0, 8.0, 8.0)), _pose((-8.0, -8.0, -8.0)))
    virtual_object = BimanualVirtualObject(_pose((0.0, 0.0, 0.10)))
    captured = virtual_object.update(initial, VirtualObjectMode.CAPTURE)
    active = virtual_object.update(moved, VirtualObjectMode.CAPTURED)
    attachments = captured.attachments_O_left_right.copy()

    held = virtual_object.update(ignored, VirtualObjectMode.HOLD)

    assert held.mode is VirtualObjectMode.HOLD
    np.testing.assert_allclose(held.targets_wxyz_xyz, active.targets_wxyz_xyz)
    np.testing.assert_allclose(held.T_W_O, active.T_W_O)
    np.testing.assert_allclose(held.attachments_O_left_right, attachments)


def test_gauge_rebase_preserves_both_reconstructed_world_hand_targets() -> None:
    hands = _hands(_pose((0.3, 0.2, 0.8)), _pose((0.3, -0.2, 0.8)))
    old_T_R_O = _pose((0.0, 0.0, 0.10))
    new_T_R_O = _pose((0.10, 0.0, 0.0))
    captured = BimanualVirtualObject(old_T_R_O).update(
        hands, VirtualObjectMode.CAPTURE
    )
    assert captured.T_W_O is not None
    assert captured.attachments_O_left_right is not None

    rebased = rebase_captured_virtual_object(
        captured.T_W_O,
        captured.attachments_O_left_right,
        old_T_R_O,
        new_T_R_O,
    )

    for hand in range(2):
        old_world_hand = compose_pose_wxyz_xyz(
            captured.T_W_O, captured.attachments_O_left_right[hand]
        )
        new_world_hand = compose_pose_wxyz_xyz(
            rebased.T_W_O, rebased.attachments_O_left_right[hand]
        )
        np.testing.assert_allclose(new_world_hand, old_world_hand, atol=1.0e-15)


def test_free_is_pass_through_and_reset_makes_state_uncaptured() -> None:
    hands = _hands(_pose((0.3, 0.2, 0.8)), _pose((0.3, -0.2, 0.8)))
    virtual_object = BimanualVirtualObject(_pose((0.0, 0.0, 0.10)))

    free = virtual_object.update(hands, VirtualObjectMode.FREE)
    np.testing.assert_allclose(free.targets_wxyz_xyz, hands)
    assert not free.captured
    virtual_object.update(hands, VirtualObjectMode.CAPTURE)
    virtual_object.reset()
    assert not virtual_object.captured
    assert virtual_object.attachments_O_left_right is None
    with pytest.raises(ValueError, match="prior CAPTURE"):
        virtual_object.update(hands, VirtualObjectMode.CAPTURED)


@pytest.mark.parametrize(
    "bad_pose",
    [
        np.zeros(7),
        np.asarray([1.0, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0]),
        np.ones(6),
    ],
)
def test_invalid_poses_fail_explicitly(bad_pose: np.ndarray) -> None:
    with pytest.raises(ValueError):
        normalize_pose_wxyz_xyz(bad_pose)


def test_invalid_modes_and_hold_without_prior_target_fail() -> None:
    hands = _hands(_pose((0.3, 0.2, 0.8)), _pose((0.3, -0.2, 0.8)))
    virtual_object = BimanualVirtualObject(_pose((0.0, 0.0, 0.10)))
    with pytest.raises(ValueError, match="unsupported"):
        virtual_object.update(hands, "APPROACH")
    with pytest.raises(ValueError, match="previous"):
        virtual_object.update(hands, VirtualObjectMode.HOLD)


def test_hold_with_invalid_current_payload_returns_last_valid_target() -> None:
    hands = _hands(_pose((0.3, 0.2, 0.8)), _pose((0.3, -0.2, 0.8)))
    virtual_object = BimanualVirtualObject(_pose((0.10, 0.0, 0.0)))
    captured = virtual_object.update(hands, VirtualObjectMode.CAPTURE)
    invalid = np.full((2, 7), np.nan)

    held = virtual_object.update(invalid, VirtualObjectMode.HOLD, valid=False)

    assert held.mode is VirtualObjectMode.HOLD
    np.testing.assert_allclose(held.targets_wxyz_xyz, captured.targets_wxyz_xyz)
    np.testing.assert_allclose(
        held.attachments_O_left_right, captured.attachments_O_left_right
    )


@pytest.mark.parametrize("width", [0.08, 0.12, 0.20])
def test_side_grasp_width_has_literal_gap_and_object_origin_midpoint(width: float) -> None:
    attachments = side_grasp_attachments(
        width,
        grasp_axis=1,
        left_wxyz=[1.0, 0.0, 0.0, 0.0],
        right_wxyz=[0.0, 1.0, 0.0, 0.0],
        clearance_m=0.01,
    )

    expected_gap = width + 0.02
    assert np.linalg.norm(attachments[0, 4:] - attachments[1, 4:]) == pytest.approx(
        expected_gap
    )
    np.testing.assert_allclose(0.5 * (attachments[0, 4:] + attachments[1, 4:]), 0.0)
    np.testing.assert_allclose(attachments[0, 4:], [0.0, expected_gap / 2.0, 0.0])
    np.testing.assert_allclose(attachments[1, 4:], [0.0, -expected_gap / 2.0, 0.0])


def test_side_grasp_quaternion_sign_is_invariant() -> None:
    positive = side_grasp_attachments(
        0.12, [1.0, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0], [0.8, -0.2, 0.0, 0.0]
    )
    negative = side_grasp_attachments(
        0.12, [1.0, 0.0, 0.0], [-0.8, -0.2, 0.0, 0.0], [-0.8, 0.2, 0.0, 0.0]
    )

    np.testing.assert_allclose(positive, negative, atol=1.0e-15)


def test_side_grasp_can_update_before_capture_then_freezes_atomically() -> None:
    hands = _hands(_pose((0.0, 0.2, 0.8)), _pose((0.0, -0.2, 0.8)))
    first = SideGraspConfig(0.08, 1, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    second = SideGraspConfig(0.12, 1, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    virtual_object = BimanualVirtualObject(_pose((0.10, 0.0, 0.0)), side_grasp=first)
    virtual_object.configure_side_grasp(second)

    virtual_object.update(hands, VirtualObjectMode.CAPTURE)
    frozen = virtual_object.attachments_O_left_right.copy()

    assert virtual_object.captured_side_grasp_width_m == pytest.approx(0.12)
    with pytest.raises(ValueError, match="captured"):
        virtual_object.configure_side_grasp(first)
    np.testing.assert_allclose(virtual_object.attachments_O_left_right, frozen)


def test_reset_allows_side_grasp_reconfiguration() -> None:
    hands = _hands(_pose((0.0, 0.2, 0.8)), _pose((0.0, -0.2, 0.8)))
    initial = SideGraspConfig(0.08, 0, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    replacement = SideGraspConfig(0.20, 2, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    virtual_object = BimanualVirtualObject(_pose((0.10, 0.0, 0.0)), side_grasp=initial)
    virtual_object.update(hands, VirtualObjectMode.CAPTURE)

    virtual_object.reset()
    virtual_object.configure_side_grasp(replacement)
    virtual_object.update(hands, VirtualObjectMode.CAPTURE)

    assert virtual_object.captured_side_grasp_width_m == pytest.approx(0.20)


@pytest.mark.parametrize(
    "arguments",
    [
        (0.0, 0, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 0.0),
        (-0.1, 0, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 0.0),
        (0.1, 3, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 0.0),
        (0.1, [1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 0.0),
        (0.1, 0, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], -0.01),
    ],
)
def test_invalid_side_grasp_geometry_is_rejected(arguments: tuple[object, ...]) -> None:
    with pytest.raises(ValueError):
        side_grasp_attachments(*arguments)
