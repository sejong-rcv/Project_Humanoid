import numpy as np
from igris_object_qp.integrated_handover import IntegratedHandover
from test_object_handover import FakeQP


def test_gui_arm_hold_is_idempotent_and_reconnect_releases_it():
    q=np.zeros(31);h=IntegratedHandover(q,FakeQP(),q);h.enable()
    h.action('arm_hold_on');h.action('arm_hold_on')
    assert h.arm_hold
    _,status=h.step(q,fresh=True,waist_axis=1)
    assert status=='ARM_HOLD'
    h.action('tow3_reconnect')
    assert not h.arm_hold and h.mode=='TOW3' and h.reanchor


def test_hold_yaw_pause_and_ready_return():
    q=np.zeros(31);q[0]=.2
    ready=q.copy();ready[15]=.1
    h=IntegratedHandover(q,FakeQP(),ready);h.action('enable')
    h.action('arm_hold')
    out,status=h.step(q,fresh=True,waist_axis=1)
    assert status=='ARM_HOLD' and out[0]>.2
    np.testing.assert_array_equal(out[15:],q[15:])
    h.action('pause');held=h.q.copy()
    np.testing.assert_array_equal(h.step(q,fresh=True,waist_axis=1)[0],held)
    h.action('enable');h.action('ready');yaw=h.q[0]
    for _ in range(200):out,status=h.step(q,fresh=True)
    assert status=='READY' and out[0]==yaw
    np.testing.assert_allclose(out[15:29],ready[15:29],atol=1e-6)
    h.action('pause');h.action('enable')
    assert not h.at_ready


def test_gap_blocks_waist_and_invalid_interval():
    import pytest
    q=np.zeros(31);h=IntegratedHandover(q,FakeQP(),q);h.enable()
    np.testing.assert_array_equal(h.step(None,fresh=False,waist_axis=1)[0],q)
    with pytest.raises(ValueError):h.step(q,fresh=True,dt=float('nan'))


def test_walk_low_mode_never_integrates_waist_or_tracks_tow_tilt():
    q=np.zeros(31);q[0]=.31;q[1]=.1;q[2]=-.1
    source=q.copy();source[0]=1.;source[1]=-.3;source[2]=.2
    h=IntegratedHandover(q,FakeQP(),q,allow_waist=False);h.enable()
    out,status=h.step(source,fresh=True,waist_axis=1)
    assert status=='BLENDING'
    np.testing.assert_array_equal(out[:3],q[:3])


def test_tow_roll_pitch_follow_but_yaw_is_joystick_owned():
    q=np.zeros(31);q[:3]=[.2,.05,-.03]
    source=q.copy();source[:3]=[1.3,-.12,.09]
    h=IntegratedHandover(q,FakeQP(),q);h.enable()
    out,status=h.step(source,fresh=True,waist_axis=0.)
    assert status=='BLENDING'
    assert out[0]==q[0]
    np.testing.assert_array_equal(out[1:3],source[1:3])
    out,_=h.step(source,fresh=True,waist_axis=.5)
    assert out[0]>q[0]
    np.testing.assert_array_equal(out[1:3],source[1:3])


def test_real_handover_without_qp_keeps_tow3_hold_and_ready():
    from igris_object_qp.tow3_continuous import Tow3ContinuousHandover

    q=np.zeros(31)
    ready=q.copy();ready[15]=.01
    h=Tow3ContinuousHandover(q,None,ready)
    h.enable()
    h.action('qp')
    assert h.mode=='TOW3'
    h.action('arm_hold')
    _,status=h.step(q,fresh=True)
    assert status=='ARM_HOLD'
    h.action('ready')
    for _ in range(400):
        out,status=h.step(q,fresh=True)
    assert status=='READY'
    np.testing.assert_allclose(out[15:29],ready[15:29],atol=1e-6)
