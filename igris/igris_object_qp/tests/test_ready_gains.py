from types import SimpleNamespace
import numpy as np
import pytest
from igris_core.core.motion import Motion
from igris_core import URDF_JOINT_NAMES
from igris_object_qp.ready_gains import READY_PD, ARM_NAMES, enter_ready_gains, restore_tracking_gains


def motion_fixture(overlay=False):
    m=Motion.__new__(Motion)
    m._require_entered=lambda:None
    m._owned_axes=set(range(15,29))
    m._overlay_external_command=overlay
    m._manufacturer_internal_walk=overlay
    m._initial_position_source='measured'
    m._kp=[200.]*31;m._kd=[5.]*31
    m._current_q=[0.]*31
    m._minimum_motion_duration_s=.01
    m._live_kp=m._kp.copy();m._live_kd=m._kd.copy()
    m._home_waist_reference=None
    m._gain_profile='manufacturer';m._gain_overrides={}
    m._kinematic_modes=(0,0,0,1,1)
    now=[0.];m._backend=SimpleNamespace(clock=lambda:now[0])
    commands=[]
    def servo(targets,*,duration,duration_unit,interpolation):
        assert duration_unit=='s'
        assert targets==dict.fromkeys(ARM_NAMES,0.) and duration==.01 and interpolation=='linear'
        prior=commands[-1] if commands else dict(kp=m._live_kp,kd=m._live_kd)
        m._check_live_gains(prior)
        state=dict(command_q=[0.]*31,joint_q=[0.]*31,motor_q=[0.]*31,kp=m._kp,kd=m._kd,kinematic_modes=m._kinematic_modes)
        commands.append(m._compose_command(state,[0.]*31))
        now[0]+=duration
    m.servo=servo
    return m,commands,now


@pytest.mark.parametrize('overlay',[False,True])
def test_screenshot_values_sent_arms_only_and_restore(overlay):
    m,commands,now=motion_fixture(overlay)
    baseline=m.gains_snapshot(ARM_NAMES)
    assert enter_ready_gains(m,lambda:False)
    assert len(commands)==50
    for i,name in enumerate(ARM_NAMES,15):
        assert commands[-1]['kp'][i]==READY_PD[name]['kp']
        assert commands[-1]['kd'][i]==READY_PD[name]['kd']
    for c in commands:
        assert c['q']==[0.]*31
        assert c['kp'][:15]+c['kp'][29:]==[200.]*17
        assert c['kd'][:15]+c['kd'][29:]==[5.]*17
    assert enter_ready_gains(m,lambda:False) and len(commands)==50
    assert m.gains_snapshot(ARM_NAMES)==READY_PD  # Retained at end, not restored automatically.
    assert restore_tracking_gains(m,lambda:False)
    assert len(commands)==100
    assert m.gains_snapshot(ARM_NAMES)==baseline


def test_gain_validation_and_ownership_before_publish():
    m,commands,_=motion_fixture()
    for gains in ({URDF_JOINT_NAMES[0]:dict(kp=10.,kd=1.)},
                  {ARM_NAMES[0]:dict(kp=float('nan'),kd=1.)},
                  {ARM_NAMES[0]:dict(kp=-1.,kd=1.)}):
        with pytest.raises(ValueError):m.transition_gains(gains)
    assert not commands and m._kp==[200.]*31


def test_only_recent_authored_gain_feedback_is_accepted():
    m,commands,now=motion_fixture()
    enter_ready_gains(m,lambda:False)
    m._check_live_gains(commands[5])
    altered=dict(kp=commands[5]['kp'].copy(),kd=commands[5]['kd'])
    altered['kp'][15]=999.
    with pytest.raises(RuntimeError,match='gains changed'):m._check_live_gains(altered)
    now[0]+=3.
    with pytest.raises(RuntimeError,match='gains changed'):m._check_live_gains(commands[5])
    m._check_live_gains(commands[-1])


def test_cancel_does_not_restore_stiffness_or_continue_publishing():
    m,commands,_=motion_fixture()
    assert not enter_ready_gains(m,lambda:len(commands)>=5)
    assert len(commands)==5
    partial=m._kp.copy()
    assert not restore_tracking_gains(m,lambda:True)
    assert m._kp==partial and len(commands)==5
