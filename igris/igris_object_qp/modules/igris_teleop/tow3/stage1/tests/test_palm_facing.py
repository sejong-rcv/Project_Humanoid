from __future__ import annotations

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.palm_facing import (
    palm_center_poses,
    palm_facing_diagnostics,
    palm_facing_hand_root_targets,
)


def _hands() -> HandPoses:
    return HandPoses(
        Pose([0.30, 0.20, 0.40], [1.0, 0.0, 0.0, 0.0]),
        Pose([0.30, -0.20, 0.40], [1.0, 0.0, 0.0, 0.0]),
    )


def test_palm_targets_keep_roots_and_face_inward() -> None:
    targets = palm_facing_hand_root_targets(_hands(), pelvis_wxyz=[1.0, 0.0, 0.0, 0.0])
    centers = palm_center_poses(targets)
    diagnostics = palm_facing_diagnostics(
        targets, pelvis_wxyz=[1.0, 0.0, 0.0, 0.0]
    )

    np.testing.assert_allclose(targets.left.position, _hands().left.position)
    np.testing.assert_allclose(targets.right.position, _hands().right.position)
    np.testing.assert_allclose(centers.left.position, [0.425, 0.20, 0.40])
    np.testing.assert_allclose(centers.right.position, [0.425, -0.20, 0.40])
    assert diagnostics.left_facing_error_rad < 1.0e-12
    assert diagnostics.right_facing_error_rad < 1.0e-12


def test_degenerate_palm_center_line_is_rejected() -> None:
    hands = HandPoses(
        Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0]),
        Pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0]),
    )
    try:
        palm_facing_hand_root_targets(hands, pelvis_wxyz=[1.0, 0.0, 0.0, 0.0])
    except ValueError as exc:
        assert "palm-center line" in str(exc)
    else:
        raise AssertionError("degenerate palm-center line was accepted")
