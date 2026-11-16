import numpy as np
import pytest
from igris_object_qp.continuous_tracking import ArmTrackingLimits, ContinuousArmTracker


def test_shoulder_interpolation_toggle_preserves_other_joints_and_speed_limits():
    on = ContinuousArmTracker(np.zeros(31))
    off = ContinuousArmTracker(np.zeros(31))
    shoulders = [15,16,17,22,23,24]
    other = [i for i in range(31) if i not in shoulders]
    target = np.full(31, .3)
    for sign in (1, -1):
        for _ in range(30):
            previous = off.q.copy()
            expected = on.step(sign*target)
            actual = off.step(sign*target, shoulder_interpolation_enabled=False)
            np.testing.assert_array_equal(actual[other], expected[other])
            np.testing.assert_allclose(actual[shoulders]-previous[shoulders], sign*off.limits.shoulder*.01)
    assert not np.array_equal(on.q[shoulders], off.q[shoulders])
    previous_velocity = off.velocity.copy()
    off.step(target, shoulder_interpolation_enabled=True)
    assert np.all(abs(off.velocity-previous_velocity) <= off.limits.velocity.ravel()/.25*.01+1e-12)
    close_target = off.q.copy();close_target[shoulders] += .0001
    np.testing.assert_allclose(off.step(close_target, shoulder_interpolation_enabled=False)[shoulders],
                               close_target[shoulders])


def test_limits_and_acceleration_on_reversal():
    c = ContinuousArmTracker(np.zeros(31))
    last_q, last_v = c.q.copy(), c.velocity.copy()
    for k in range(1200):
        target = np.zeros(31)
        target[15:29] = (.4 if k < 400 else -.4 if k < 800 else 0.)
        target[:15] = 100  # Not owned: must never follow.
        q = c.step(target)
        np.testing.assert_allclose((q[15:29]-last_q[15:29])/.01, c.velocity, atol=1e-12)
        assert np.all(abs(c.velocity) <= c.limits.velocity.ravel()+1e-12)
        assert np.all(abs(c.velocity-last_v)/.01 <= c.limits.velocity.ravel()/.25+1e-12)
        np.testing.assert_array_equal(q[:15], np.zeros(15))
        last_q, last_v = q, c.velocity.copy()
    assert np.max(abs(c.q[15:29])) < .001


def test_hold_resume_transition_no_old_velocity_or_queue():
    c = ContinuousArmTracker(np.zeros(31))
    target = np.ones(31)*.4
    for _ in range(50): c.step(target)
    held = c.hold()
    assert np.all(c.velocity == 0.)
    c.begin_transition()
    np.testing.assert_array_equal(c.step(-target), held)
    for _ in range(600): c.step(-target)
    np.testing.assert_allclose(c.q[15:29], -.4, atol=.001)
    # Mode switch while moving keeps velocity; no artificial reset.
    c.step(target)
    v = c.velocity.copy()
    c.begin_transition()
    np.testing.assert_array_equal(c.velocity, v)


@pytest.mark.parametrize('input_ticks', [1, 2])
def test_damped_filter_tracks_50_and_100_hz_input_with_bounded_lag(input_ticks):
    c = ContinuousArmTracker(np.zeros(31))
    for k in range(300):
        target = np.zeros(31); target[15:29] = .1*(k//input_ticks*input_ticks+1)*.01
        q = c.step(target)
        assert np.all(q[15:29] <= target[15:29]+1e-12)
    lag = (target[15:29]-q[15:29])/.1
    assert np.all((lag > .12) & (lag < .14))


@pytest.mark.parametrize('angle', [.0001, .01, .1, .2, .3, .4, .5, np.deg2rad(30), -.5, 1., 2.])
def test_stationary_target_from_rest_no_overshoot(angle):
    c = ContinuousArmTracker(np.zeros(31)); target = np.zeros(31)
    target[15:29] = angle
    for _ in range(600):
        q = c.step(target)[15:29]
        assert np.all(q*np.sign(angle) >= -1e-12)
        assert np.all(q*np.sign(angle) <= abs(angle)+1e-12)
    np.testing.assert_allclose(q, angle, atol=1e-8)


@pytest.mark.parametrize('kwargs', [{'shoulder':.61}, {'elbow':.49}, {'wrist':float('nan')}, {'ramp_seconds':0}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError): ArmTrackingLimits(**kwargs)


def test_core_linear_stream_preserves_guards_and_owned_axes():
    from test_hoist_session import fixture_backend
    from igris_core import Robot, URDF_JOINT_NAMES
    from igris_object_qp.hoist_hold import hoist_motion
    from pathlib import Path
    profile = Path(__file__).parents[1]/'config/ig17.hoist_object_qp.toml'
    b = fixture_backend()
    with Robot(config=profile, backend=b, minimum_motion_duration_s=.01) as robot:
        robot.attach_low()
        with hoist_motion(robot) as motion:
            c = ContinuousArmTracker(motion._current_q)
            target = c.q.copy(); target[15] += .15; target[19] += .25
            for _ in range(200):
                q = c.step(target)
                motion.servo(dict(zip(URDF_JOINT_NAMES[15:29], q[15:29])), duration=.01,
                             interpolation='linear', velocity_limits=c.limits.core_velocity_limits())
            assert len(b.published) == 200  # No duplicate segment-start samples.
            assert all(row['interpolation'] == 'linear' for row in motion.trace)
            for frame in b.published:
                assert frame['q'][3:15] == b.published[0]['q'][3:15]
            with pytest.raises(ValueError, match='velocity limit'):
                motion.servo({'l_shoulder_pitch': 1.}, duration=.01,
                             interpolation='linear', velocity_limits={'l_shoulder_pitch':.4})
            with pytest.raises(ValueError):
                motion.servo({'l_knee_pitch':.1}, duration=.01, interpolation='linear')
            b.current['estop'] = True
            with pytest.raises(RuntimeError, match='stop|E-stop|estop'):
                motion.servo({'l_shoulder_pitch':c.q[15]}, duration=.01, interpolation='linear')


def test_linear_rejects_bad_period_and_default_servo_unchanged():
    from test_hoist_session import fixture_backend
    from igris_core import Robot
    b = fixture_backend()
    with Robot(backend=b, minimum_motion_duration_s=.01) as robot:
        robot.attach_low()
        with robot.motion(owned_joints=['arms']) as motion:
            with pytest.raises(ValueError, match='multiple of 10 ms'):
                motion.servo({'l_shoulder_pitch':0.}, duration=.015, interpolation='linear')
            motion.servo({'l_shoulder_pitch':0.}, duration=.02)
            assert len(b.published) == 3
            assert all(row['interpolation'] == 'quintic' for row in motion.trace)


def test_linear_checks_intermediate_path_not_just_endpoint():
    from test_hoist_session import fixture_backend
    from igris_core import Robot
    from igris_core.safety.layers import SafetyReport
    b = fixture_backend()
    with Robot(backend=b, minimum_motion_duration_s=.01) as robot:
        robot.attach_low()
        with robot.motion(owned_joints=['arms']) as motion:
            checked = []
            def check(method, q):
                checked.append(q[15])
                return SafetyReport(not (.002 < q[15] < .004), ('synthetic collision',))
            motion._safety_call = check
            with pytest.raises(RuntimeError, match='synthetic collision'):
                motion.servo({'l_shoulder_pitch':.006}, duration=.02, interpolation='linear')
            assert checked == pytest.approx([.003])
            assert not b.published
