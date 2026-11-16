from __future__ import annotations

import numpy as np

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.palm_approach import (
    palm_approach_hand_root_targets,
    palm_gap_m,
)


def _hands() -> HandPoses:
    return HandPoses(
        Pose([0.30, 0.30, 0.40], [1.0, 0.0, 0.0, 0.0]),
        Pose([0.30, -0.30, 0.40], [1.0, 0.0, 0.0, 0.0]),
    )


def test_palm_gap_uses_the_packaged_hand_root_offset() -> None:
    assert np.isclose(palm_gap_m(_hands()), 0.60)


def test_approach_moves_both_hand_roots_symmetrically() -> None:
    targets = palm_approach_hand_root_targets(
        _hands(), approach_ratio=0.5, minimum_gap_m=0.2
    )

    np.testing.assert_allclose(targets.left.position, [0.30, 0.20, 0.40])
    np.testing.assert_allclose(targets.right.position, [0.30, -0.20, 0.40])


def test_approach_rejects_ratio_outside_contract() -> None:
    try:
        palm_approach_hand_root_targets(_hands(), approach_ratio=1.1)
    except ValueError as exc:
        assert "approach_ratio" in str(exc)
    else:
        raise AssertionError("out-of-range approach ratio was accepted")
