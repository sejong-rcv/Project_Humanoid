import numpy as np
from igris_object_qp.tow3_continuous import (
    WAIST_ACCELERATION_LIMIT_RAD_S2,
    WAIST_VELOCITY_LIMIT_RAD_S,
    WAIST_STREAM_PERIOD_S,
    Tow3ContinuousHandover,
    send_handover_target,
)
from test_phased_tracking import QP


def test_roll_pitch_follow_tow_during_arm_hold_and_pause_freezes_waist():
    q=np.zeros(31)
    h=Tow3ContinuousHandover(q,QP(),q);h.enable();h.action('arm_hold_on')
    source=q.copy();source[1:3]=(.08,-.1)
    previous_commanded_rate=np.zeros(2)
    for _ in range(100):
        old=h.q.copy();out,status=h.step(source,fresh=True,waist_axis=.5)
        assert status=='ARM_HOLD'
        assert np.max(abs(out[1:3]-old[1:3])) <= WAIST_VELOCITY_LIMIT_RAD_S*.02+1e-12
        np.testing.assert_array_equal(out[3:],q[3:])
        np.testing.assert_allclose(out[0]-old[0],(.5/1.875)*.5*.02)
        commanded_rate=np.asarray(h.waist_diagnostics['commanded_sample_rates_rad_s'])[-1,1:3]
        assert max(abs(commanded_rate-previous_commanded_rate)) <= WAIST_ACCELERATION_LIMIT_RAD_S2*.02+1e-12
        previous_commanded_rate=commanded_rate
        assert max(h.waist_diagnostics['commanded_peak_rate_rad_s'][1:]) <= WAIST_VELOCITY_LIMIT_RAD_S+1e-12
    np.testing.assert_allclose(out[1:3],source[1:3],atol=1e-6)

    held=out.copy()
    changed_source=source.copy();changed_source[1:3]=(-.08,.1)
    gap,status=h.step(changed_source,fresh=False,waist_axis=-.5)
    assert status=='INPUT_HOLD'
    np.testing.assert_array_equal(gap,held)
    h.pause()
    paused,status=h.step(changed_source,fresh=True,waist_axis=-.5)
    assert status=='PAUSED'
    np.testing.assert_array_equal(paused,held)


def test_waist_continuous_samples_and_core_packets():
    from test_walk_low_authority import backend, PolicyOwnedWalkRobot
    b=backend()
    with PolicyOwnedWalkRobot(backend=b,walk_low_minimum_motion_duration_s=.01,
                             walk_low_max_velocity_rad_s=1.) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            h=Tow3ContinuousHandover(motion._current_q,QP(),motion._current_q);h.enable()
            source=h.q.copy();source[1:3]=(.06,-.08)
            initial=h.q.copy()
            for k in range(140):
                if k==110:
                    before_reversal=h.q[1:3].copy()
                    source[1:3]=(-.06,.08)
                start=h.q.copy();q,_=h.step(source,fresh=True,waist_axis=.5)
                assert np.max(abs(q[1:3]-start[1:3])) <= WAIST_VELOCITY_LIMIT_RAD_S*.02+1e-12
                if h.stream_samples is not None:
                    rates=np.diff(np.vstack((start[:3],h.stream_samples[:,:3])),axis=0)/WAIST_STREAM_PERIOD_S
                    assert np.max(np.abs(rates[:,1:3])) <= WAIST_VELOCITY_LIMIT_RAD_S+1e-12
                    np.testing.assert_allclose(h.stream_samples[0,0],(start[0]+q[0])/2)
                assert send_handover_target(motion,h,q,allow_waist=True,stopped=lambda:False)
                np.testing.assert_allclose(motion._current_q[:3],q[:3])
                np.testing.assert_array_equal(motion._current_q[3:15],initial[3:15])
        assert before_reversal is not None
        assert h.q[1] < before_reversal[0] and h.q[2] > before_reversal[1]
    assert b.holds==0
    assert not {'hold','stop','walk','low'} & set(b.events)


def test_ready_return_does_not_follow_waist():
    q=np.zeros(31);ready=q.copy();ready[15]=.3
    h=Tow3ContinuousHandover(q,QP(),ready);h.enable();h.action('ready')
    source=q.copy();source[1:3]=(.1,-.1)
    out,status=h.step(source,fresh=True,waist_axis=1)
    assert status=='RETURNING_READY'
    np.testing.assert_array_equal(out[:3],q[:3])
