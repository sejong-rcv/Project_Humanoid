from igris_object_qp.walk_low_panel import walk_low_blockers


def test_prepare_request_requires_confirmation_and_sets_transition():
    from types import SimpleNamespace
    from igris_object_qp.walk_low_panel import WalkLowPanel
    import pytest
    panel = WalkLowPanel.__new__(WalkLowPanel)
    calls = []
    panel.confirm = SimpleNamespace(value=False)
    panel.session = SimpleNamespace(start=lambda p, **kw: calls.append((p,kw)))
    with pytest.raises(RuntimeError,match='Confirm'):
        panel._request('prepare',None)
    assert not calls
    panel.confirm.value = True
    panel._request('prepare',None)
    assert calls == [(None, {'transition':True})]
    assert panel.confirm.value is False


def packet(**changes):
    robot=dict(fresh=True,real=True,mode='WALK_LOW',initialized=True,torque_on=True,
        estop=False,other_writer=True,external_lowcmd={'q':[0.]*31},external_lowcmd_age_s=.01)
    robot.update(changes)
    return dict(kind='READ_ONLY',ipc_age_s=.1,robot=robot)


def test_panel_requires_walk_state_not_external_policy_frame():
    assert walk_low_blockers(packet())==[]
    assert walk_low_blockers(packet(other_writer=False,external_lowcmd=None,external_lowcmd_age_s=None))==[]
    assert 'WALK_LOW not active' in walk_low_blockers(packet(mode='LOW'))


def test_tow3_gui_fallback_toggles_right_c_function_only():
    from types import SimpleNamespace
    from igris_object_qp.walk_low_panel import WalkLowPanel
    calls=[];enabled=[];status=['WAIT_TOW3_ENABLE']
    panel=SimpleNamespace(
        session=SimpleNamespace(snapshot=lambda:dict(status=status[0]),
            tow3_control=lambda value:calls.append(('control',value)),
            action=lambda action,stamp:calls.append(('action',action))),
        real_buttons=SimpleNamespace(set_enabled=lambda value:enabled.append(value)))
    WalkLowPanel._request(panel,'tow3_toggle',None)
    assert calls[0]==('control',True) and calls[1][0:2]==('action','tow3_reconnect')
    assert enabled==[True]
    status[0]='TOW3_CONTINUOUS_TRACKING';calls.clear()
    WalkLowPanel._request(panel,'tow3_toggle',None)
    assert calls==[('control',False)] and enabled==[True,False]

def test_physical_right_c_pause_does_not_turn_into_arm_hold():
    from types import SimpleNamespace
    from igris_object_qp.walk_low_panel import WalkLowPanel
    calls=[];enabled=[]
    panel=SimpleNamespace(
        session=SimpleNamespace(
            tow3_control=lambda value:calls.append(('control',value)),
            action=lambda action,stamp:calls.append(('action',action))),
        real_buttons=SimpleNamespace(set_enabled=lambda value:enabled.append(value)))
    WalkLowPanel._request(panel,'tow3_pause',None)
    assert calls==[('control',False)]
    assert enabled==[False]
