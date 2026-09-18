import numpy as np
import pytest
from igris_core.joint_trajectory import OnlineJointTrajectory
from .test_walk_motion import Backend, Guard, GAINS
from igris_core import Motion


def test_online_retarget_is_c2_and_missing_targets_end_at_rest():
    curve = OnlineJointTrajectory(np.zeros(31))
    target = np.zeros(31); target[15] = .02
    curve.retarget(0., target, .1)
    before = [curve.sample(.04, d) for d in range(3)]
    target[15] = -.01
    curve.retarget(.04, target, .1)
    for d in range(3):
        np.testing.assert_allclose(curve.sample(.04, d), before[d], atol=1e-10)
    np.testing.assert_allclose(curve.sample(.14), target, atol=1e-12)
    np.testing.assert_allclose(curve.sample(.5, 1), 0., atol=1e-12)
    np.testing.assert_allclose(curve.sample(.5, 2), 0., atol=1e-12)
    with pytest.raises(ValueError): curve.retarget(.03, target, .1)
    with pytest.raises(ValueError): curve.retarget(.2, target * np.nan, .1)


def test_stream_uses_core_deadlines_and_continues_when_ik_has_no_update():
    backend, guard = Backend(), Guard()
    curve = OnlineJointTrajectory(np.zeros(31))
    target = np.zeros(31); target[15] = .01
    curve.retarget(0., target, .1)
    def sample(t):
        # No subsequent IK result: the publisher must still run and hold.
        return curve.sample(t) if t <= .5 else None
    with Motion.walk_low(backend, gains=GAINS, safety=guard) as motion:
        motion.follow_stream(sample)
    assert len(backend.sent) == 51 and backend.released == 1
    np.testing.assert_allclose(np.diff([t for t, _ in backend.sent]), .01, atol=1e-12)
    assert backend.sent[-1][1]['q'][15] == pytest.approx(.01)


def test_moving_targets_keep_speed_despite_irregular_arrival_and_stop_if_lost():
    curve = OnlineJointTrajectory(np.zeros(31))
    velocity = np.zeros(31); velocity[15] = .1
    # Source timestamps stay at 30 Hz; transport/IK age varies independently.
    for i in range(90):
        source = i / 30
        received = source + (.012, .025, .018)[i % 3]
        target = velocity * source
        before = [curve.sample(received, d) for d in range(4)]
        curve.retarget(received, target, source + .1 - received, velocity=velocity)
        for d in range(4):
            np.testing.assert_allclose(curve.sample(received, d), before[d], atol=1e-9)
        if i > 45:
            np.testing.assert_allclose(curve.sample(received), velocity * (received - .1), atol=1e-7)
            np.testing.assert_allclose(curve.sample(received, 1), velocity, atol=1e-6)
    endpoint = source + .1
    np.testing.assert_allclose(curve.sample(endpoint), target, atol=1e-9)
    np.testing.assert_allclose(curve.sample(endpoint, 1), velocity, atol=1e-9)
    for d in range(4):
        np.testing.assert_allclose(curve.sample(endpoint - 1e-8, d),
                                   curve.sample(endpoint + 1e-8, d), atol=1e-3)
    assert target[15] < curve.sample(endpoint + 1.)[15] < target[15] + .01
    for d in range(1, 4):
        np.testing.assert_allclose(curve.sample(endpoint + 1., d), 0., atol=1e-10)
    for invalid in (np.zeros(30), np.full(31, np.nan)):
        with pytest.raises(ValueError):
            curve.retarget(endpoint + 1., target, .1, velocity=invalid)
