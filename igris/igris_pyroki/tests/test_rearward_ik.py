import numpy as np
import pytest
from igris_pyroki.solver import BimanualIK


def test_rearward_axes_are_torso_relative_and_opposite_outward():
    from igris_pyroki.rearward_ik import rearward_targets
    # torso rotated +90deg around Z: back=-worldY, left-out=-worldX.
    axes, targets = rearward_targets(np.zeros((2,3)), [2**-.5,0,0,2**-.5], .02, .01)
    np.testing.assert_allclose(axes[:,0], [[0,-1,0],[0,-1,0]], atol=1e-7)
    np.testing.assert_allclose(axes[:,1], [[-1,0,0],[1,0,0]], atol=1e-7)
    np.testing.assert_allclose(targets, [[.02,.01],[.02,.01]], atol=1e-7)
    for value in (-.1, float("nan")):
        with pytest.raises(ValueError):
            rearward_targets(np.zeros((2,3)), [1,0,0,0], value, 0)


def test_rearward_solve_keeps_hands_and_fixed_joints():
    from igris_pyroki.rearward_ik import RearwardBimanualIK
    ik = RearwardBimanualIK()
    q = ik.default_configuration()
    hands = ik.forward(q)
    ik.set_rearward_reference(q, rearward_m=.01, outward_m=0.)
    before = ik.elbow_projection(q)
    result = ik.solve(q, hands.left, hands.right)
    assert result.success, result.reasons
    after = ik.elbow_projection(result.configuration)
    assert np.mean(after[:,0] - before[:,0]) > .001
    np.testing.assert_array_equal(result.q_sdk[:15], q.q_sdk[:15])
    np.testing.assert_array_equal(result.q_sdk[29:], q.q_sdk[29:])
    actual = ik.forward(result.configuration)
    assert np.linalg.norm(actual.left.position - hands.left.position) < .008
    assert np.linalg.norm(actual.right.position - hands.right.position) < .008
