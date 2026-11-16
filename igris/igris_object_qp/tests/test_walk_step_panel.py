from types import SimpleNamespace
from igris_object_qp.walk_step_panel import WalkStepPanel, keyboard_css
from igris_object_qp.walk_step_session import walking_permission, heartbeat_permission
from test_operator_layout import Gui


def packet(**overrides):
    robot = dict(mode='WALK_LOW',real=True,torque_on=True,estop=False,
                 ages_s=dict(lowstate=.01,robotstate=.1,status=.1))
    robot.update(overrides)
    return dict(kind='READ_ONLY',ipc_age_s=.01,robot=robot)


class Session:
    def __init__(self):
        self.calls=[];self.running=False;self.directory=None
        self.state=dict(state='DISABLED',enabled=False)
    def alive(self):return self.running
    def enable(self,p,settings):
        self.calls.append(('enable',settings));self.running=True
        self.state=dict(state='IDLE',enabled=True,ready=True)
    def request(self,d):self.calls.append(('request',d))
    def stop(self,reason):self.calls.append(('stop',reason));self.running=False
    def snapshot(self):return self.state
    def heartbeat(self,p):pass
    def close(self):self.calls.append(('close',))


def test_default_panel_never_starts_sender_and_all_directions_are_disabled():
    s=Session();panel=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',session=s)
    panel.confirm.value=True
    panel.enable_button.callback(SimpleNamespace(client_id=1))
    panel.update(packet())
    assert s.calls == [] and panel.enable_button.disabled
    assert all(b.disabled for b in panel.buttons.values())


def test_enable_click_is_separate_from_direction_click_and_owns_browser():
    s=Session();p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    p.confirm.value=True;p.update(packet());assert not p.enable_button.disabled
    p.enable_button.callback(SimpleNamespace(client_id=1));p.update(packet())
    assert len(s.calls)==1 and s.calls[0][0]=='enable'
    assert s.calls[0][1]['forward_m_s']==.25
    assert s.calls[0][1]['lateral_m_s']==s.calls[0][1]['yaw_rad_s']==.4
    p.buttons['forward'].callback(SimpleNamespace(client_id=2));p.update(packet())
    assert len(s.calls)==1
    p.buttons['forward'].callback(SimpleNamespace(client_id=1));p.update(packet())
    assert s.calls[-1]==('request','forward')
    p.disconnect(SimpleNamespace(client_id=2));assert s.calls[-1][0]=='request'
    p.disconnect(SimpleNamespace(client_id=1));assert s.calls[-1][0]=='stop'


def test_wait_lift_locks_other_buttons_swing_queues_allow_all_and_zero_always_available():
    s=Session();s.running=True
    p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    s.state=dict(state='WAIT_LIFT',enabled=True,ready=True,direction='left')
    p.update(packet())
    assert not p.buttons['left'].disabled
    assert all(b.disabled for d,b in p.buttons.items() if d!='left')
    assert not p.zero_button.disabled
    s.state.update(state='SWING');p.update(packet())
    assert all(not b.disabled for b in p.buttons.values())
    p.zero_button.callback(SimpleNamespace(client_id=99));p.update(packet())
    assert s.calls[-1]==('stop','user_zero')


def test_heartbeat_gate_and_keyboard_is_scoped():
    assert walking_permission(packet())
    assert not walking_permission(packet(mode='LOW'))
    assert not walking_permission(packet(torque_on=False))
    assert not walking_permission(packet(estop=True))
    assert not walking_permission(packet(real=False))
    assert heartbeat_permission({'at':10.,'permitted':True},10.2)
    assert not heartbeat_permission({'at':10.,'permitted':True},11.)
    assert not heartbeat_permission({'at':float('nan'),'permitted':True},10.)
    buttons=[SimpleNamespace(_impl=SimpleNamespace(uuid=str(i))) for i in range(6)]
    css=keyboard_css(buttons)
    assert '33.333%' in css
    assert all(f'id="{i}"' in css for i in range(6))
    assert keyboard_css([object()])==''


def test_disconnect_cancels_queued_enable_before_owner_is_assigned():
    s=Session();p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    p.confirm.value=True;event=SimpleNamespace(client_id=1)
    p.enable_button.callback(event)
    p.buttons['forward'].callback(event)
    p.disconnect(event)
    p.update(packet())
    assert s.calls==[] and p.owner is None
    # Late callbacks from the departed browser cannot resurrect a session.
    p.enable_button.callback(event);p.update(packet());assert s.calls==[]


def test_unstable_baseline_disables_first_click():
    s=Session();s.running=True;s.state=dict(state='IDLE',enabled=True,ready=False)
    p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    p.update(packet())
    assert all(b.disabled for b in p.buttons.values())


def test_transient_wait_keeps_session_on_zero_button_and_recovers_without_click():
    s=Session();s.running=True
    s.state=dict(state='WAIT_INPUT',enabled=True,ready=False,reason='heartbeat_stale',
                 command=[0.,0.,0.],requested=3,completed=1,cancelled=2,pending=0)
    p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    p.owner=1
    stale=packet();stale['ipc_age_s']=1.
    p.update(stale)
    assert s.running and s.calls==[] and p.owner==1
    assert p.enable_button.disabled and p.enable_button.label=='보행 입력 ON · ZERO 대기'
    assert not p.zero_button.disabled
    assert all(b.disabled for b in p.buttons.values())
    assert 'WAIT_INPUT' in p.status.value and 'heartbeat_stale' in p.status.value
    assert '입력 ON' in p.status.value and '새 클릭' in p.status.value
    assert p.count.value=='3 / 1 / 0 / 2'
    s.state.update(state='IDLE',ready=True,reason=None)
    p.update(packet())
    assert s.running and s.calls==[] and p.owner==1
    assert p.enable_button.label=='보행 입력 ON'
    assert all(not b.disabled for b in p.buttons.values())
    p.zero_button.callback(SimpleNamespace(client_id=1));p.update(packet())
    assert s.calls==[('stop','user_zero')]


def test_permission_failure_shows_reason_values_and_thresholds():
    s=Session();p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    stale=packet();stale['ipc_age_s']=.8
    p.update(stale)
    assert 'ZERO 대기' in p.permission.value and 'IPC' in p.permission.value
    assert '0.800 s / 기준 0–0.500 s' in p.permission_details.content
    assert '모드: WALK_LOW / 필요: WALK_LOW' in p.permission_details.content
    p.update(packet(torque_on=False))
    assert '허용 해제' in p.permission.value and 'Torque OFF' in p.permission.value
    assert 'Torque ON: False / 필요: True' in p.permission_details.content
    p.update(packet())
    assert '검사 통과' in p.permission.value and '현장 확인' in p.permission.value
    p.confirm.value=True;p.update(packet())
    assert p.permission.value=='로봇 상태 검사 통과'


def test_worker_lowstate_gap_diagnostic_is_distinct_from_fresh_parent_gate():
    s=Session();s.running=True
    s.state=dict(state='WAIT_INPUT',enabled=True,ready=False,reason='foot sample stale',
                 lowstate_age_s=.42,heartbeat_age_s=.01,raw_mode_age_s=.05)
    p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    p.update(packet())
    assert p.permission.value=='ZERO 대기 · foot sample stale'
    assert '송신기 LowState: 0.420 s / 기준 0–0.300 s' in p.permission_details.content
    assert '송신기 heartbeat: 0.010 s / 기준 0–0.750 s' in p.permission_details.content
    assert not p.zero_button.disabled and all(b.disabled for b in p.buttons.values())


def test_missing_walk_authority_is_explicit_even_with_valid_telemetry():
    p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',session=Session())
    p.update(packet())
    assert '--allow-walk-steps' in p.permission.value and '미허용' in p.permission.value


def test_child_rejection_reports_its_snapshot_age_not_only_fresh_gui_age():
    s=Session();s.running=True
    s.state=dict(state='WAIT_INPUT',enabled=True,ready=False,reason='monitor IPC missing/stale/future',
                 input_decision=dict(allowed=False,reason='monitor IPC missing/stale/future',
                                     heartbeat=dict(ipc_age_s=.69,status_age_s=2.19)),
                 heartbeat_age_s=.2,raw_mode_age_s=.05,lowstate_age_s=.01)
    p=WalkStepPanel(SimpleNamespace(gui=Gui()),'p','x','logs',allowed=True,session=s)
    p.update(packet())
    assert 'ZERO 대기' in p.permission.value and 'IPC' in p.permission.value
    assert '모니터 IPC: 0.010 s' in p.permission_details.content
    assert '송신기가 사용한 IPC: 0.690 s / 기준 0–0.500 s' in p.permission_details.content
    assert '송신기가 사용한 status: 2.190 s / 기준 0–2.000 s' in p.permission_details.content
