import numpy as np
import pytest

from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime import retarget


def pair(left=(0, .2, 0), right=(0, -.2, 0)):
    return UpperBodyTargets(Pose(left, [1, 0, 0, 0]), Pose(right, [1, 0, 0, 0]),
                            torso=Pose([0, 0, 1], [1, 0, 0, 0]))


def test_box_mapping_scales_travel_but_keeps_squeeze_one_to_one():
    mapping = retarget.DeltaCalibration(delta_scale=.5, separation_scale=1, body_relative=False)
    mapping.calibrate(pair(), pair())
    result = mapping.map(pair((.2, .15, 0), (.2, -.15, 0)))
    np.testing.assert_allclose(result.left.position, [.1, .15, 0])
    np.testing.assert_allclose(result.right.position, [.1, -.15, 0])


def test_fixed_base_mapping_does_not_move_hands_when_operator_leans_to_look():
    mapping = retarget.DeltaCalibration(delta_scale=.75, separation_scale=1, body_relative=False)
    zero = pair()
    zero = UpperBodyTargets(zero.left, zero.right, head=Pose([0, 0, 1.6], [1, 0, 0, 0]))
    mapping.calibrate(zero, zero)
    moved_head = UpperBodyTargets(zero.left, zero.right, head=Pose([.1, 0, 1.5], [.98, 0, 0, .2]))
    mapped = mapping.map(moved_head)
    np.testing.assert_allclose(mapped.left.position, zero.left.position)
    np.testing.assert_allclose(mapped.right.position, zero.right.position)


def test_reach_projection_moves_pair_together_and_rejects_impossible_width():
    targets = pair((.7, .2, 0), (.7, -.2, 0))
    left, right, hit = retarget.clamp_bimanual_reach(
        targets.left, targets.right, [0, .2, 0], [0, -.2, 0], .5)
    assert hit
    np.testing.assert_allclose(left.position - right.position, [0, .4, 0], atol=1e-6)
    assert np.linalg.norm(left.position - [0, .2, 0]) <= .500001
    assert np.linalg.norm(right.position - [0, -.2, 0]) <= .500001
    targets = pair((0, 2, 0), (0, -2, 0))
    with pytest.raises(ValueError, match="reach"):
        retarget.clamp_bimanual_reach(targets.left, targets.right, [0, .2, 0], [0, -.2, 0], .5)


def test_independent_mapping_and_reach_do_not_move_the_other_hand():
    mapping = retarget.DeltaCalibration(delta_scale=.75, body_relative=False)
    mapping.calibrate(pair(), pair())
    mapped = mapping.map(pair((.8, .2, 0), (0, -.2, 0)))
    np.testing.assert_allclose(mapped.right.position, [0, -.2, 0])
    left, right, hit = retarget.clamp_bimanual_reach(
        mapped.left, mapped.right, [0, .2, 0], [0, -.2, 0], .5,
        preserve_relative=False)
    assert hit
    np.testing.assert_allclose(left.position, [.5, .2, 0])
    np.testing.assert_allclose(right.position, mapped.right.position)
