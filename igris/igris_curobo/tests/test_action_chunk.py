"""Policy timestamps, temporal coupling and splice continuity without a GPU."""
import numpy as np
import pytest

from igris_ik.robot.action_chunk import (
    JointActionChunk, PoseActionChunk, _fit_accelerations, _integrate,
)


def test_chunk_contract_and_continuous_bounded_temporal_fit():
    pose = np.tile([.3, .2, .4, 1., 0., 0., 0.], (16, 1))
    chunk = PoseActionChunk(pose, pose, np.zeros(16))
    pose[0, 0] = 9.
    assert chunk.left[0, 0] == .3
    for bad in (np.full((16, 7), np.nan), np.zeros((16, 7)), np.zeros((16, 6))):
        with pytest.raises(ValueError):
            PoseActionChunk(bad, chunk.right, chunk.waist_yaw)
    with pytest.raises(ValueError):
        PoseActionChunk(chunk.left, chunk.right, np.zeros(15))

    dt = .05
    q0, v0 = np.zeros(1), np.array([.1])
    reference = .1*np.arange(1, 17)[:, None]*dt
    reference[4] += .015  # Per-pose IK chatter must not become an acceleration spike.
    a = _fit_accelerations(reference, q0, v0, dt, np.array([-1.]), np.array([1.]), .5, 2., .002)
    q, v = _integrate(q0, v0, a, dt)
    assert abs(a).max() <= 2.+1e-7 and abs(v).max() <= .5+1e-7
    assert np.max(abs(np.diff(np.diff(np.r_[q0, reference[:, 0]]))/dt**2)) > 2.
    # A future observation affects an earlier interval: this is a horizon fit.
    later = reference.copy(); later[-1] += .01
    a_later = _fit_accelerations(later, q0, v0, dt, np.array([-1.]), np.array([1.]), .5, 2., .002)
    assert np.linalg.norm(a_later[:-1]-a[:-1]) > 1e-5
    full_q = np.zeros((17, 31)); full_q[:, 15] = q[:, 0]
    full_v = np.zeros_like(full_q); full_v[:, 15] = v[:, 0]
    full_a = np.zeros((16, 31)); full_a[:, 15] = a[:, 0]
    plan = JointActionChunk(dt, full_q, full_v, full_a, {})
    sampled_q, sampled_v, _ = plan.sample(np.arange(17)*dt)
    np.testing.assert_allclose(sampled_q, full_q, atol=1e-12)
    np.testing.assert_allclose(sampled_v, full_v, atol=1e-12)
    for stamp in (.05, .3, .4):
        left = plan.sample(stamp-1e-9); right = plan.sample(stamp+1e-9)
        np.testing.assert_allclose(left[0], right[0], atol=1e-8)
        np.testing.assert_allclose(left[1], right[1], atol=1e-8)
    # Splice a new plan before the old horizon ends, carrying its nonzero velocity.
    splice_q, splice_v, _ = plan.sample(.4)
    next_q, next_v = _integrate(splice_q, splice_v, np.zeros((16, 31)), dt)
    continuation = JointActionChunk(dt, next_q, next_v, np.zeros((16, 31)), {})
    np.testing.assert_array_equal(continuation.sample(0.)[0], splice_q)
    np.testing.assert_array_equal(continuation.sample(0.)[1], splice_v)
    with pytest.raises(ValueError):
        plan.sample(plan.duration_s+.001)
