import ast
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import pytest

from igris_object_qp.console_panel import ConsolePanel, mode_guidance
from igris_object_qp.console_session import (ConsoleSession, _command_worker,
                                              execute_console_command)
from igris_object_qp.simulator_ipc import read_packet, write_packet
from igris_object_qp.walk_low_confirmation import WalkLowConfirmation
from test_operator_layout import Gui


class DiagnosticSink:
    def __init__(self):self.rows=[]
    def record(self,event,**fields):self.rows.append(dict(event=event,**fields))
    def snapshot(self):return dict(path='test.jsonl',event='dispatch',reason='test',dropped=0,errors=0,error='')


class ConfirmationButton:
    def __init__(self,label):self.label=label;self.callback=None
    def on_click(self,callback):self.callback=callback


class ConfirmationModal:
    def __init__(self,title):self.title=title;self.closed=False;self.buttons=[];self.markdown=[]
    def __enter__(self):return self
    def __exit__(self,*_args):return None
    def close(self):self.closed=True


class ConfirmationGui:
    def __init__(self):self.modals=[];self.current=None
    def add_modal(self,title):
        modal=ConfirmationModal(title);self.modals.append(modal);self.current=modal;return modal
    def add_markdown(self,text):self.current.markdown.append(text)
    def add_button(self,label):
        button=ConfirmationButton(label);self.current.buttons.append(button);return button


def confirmation_event(client_id):
    return SimpleNamespace(client_id=client_id,
        client=SimpleNamespace(client_id=client_id,gui=ConfirmationGui()))


def modal_button(event,label,modal=-1):
    return next(button for button in event.client.gui.modals[modal].buttons if button.label==label)


def confirmed_walk_request(confirmation, client_id=1):
    event=confirmation_event(client_id);requests=[]
    confirmation.request(event,requests.append)
    modal_button(event,'실행').callback(event)
    assert len(requests)==1
    return requests[0],event


def diagnostic_panel(session):
    panel=ConsolePanel.__new__(ConsolePanel)
    panel.session=session;panel.requests=SimpleQueue();panel.real_buttons=__import__(
        'igris_object_qp.real_tow3_buttons',fromlist=['RealTow3Buttons']).RealTow3Buttons()
    panel.button_diagnostics=DiagnosticSink();panel.monitor=SimpleNamespace(snapshot=lambda:{})
    panel.last=0.;panel.error='';panel._last_gate_context=None;panel._gate_context_text='not_evaluated'
    return panel


@pytest.mark.parametrize('mode', ['호이스트', '보행 모드'])
def test_shoulder_toggle_reaches_input_mailbox_without_starting_robot(tmp_path, mode):
    from igris_object_qp.simulator_ipc import read_packet
    root = Path(__file__).parents[1]
    session = ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    session.select_mode(mode)
    session.active.directory = tmp_path
    panel = diagnostic_panel(session)
    panel.shoulder_interpolation = SimpleNamespace(label='어깨 추종 보간: ON')
    assert session.shoulder_interpolation_enabled is True
    for enabled in (False, True):
        panel._request('toggle_shoulder_interpolation', {})
        session.tow3_input([0.]*31, 123, [0.]*6)
        packet = read_packet(tmp_path/'tow3_input.json')
        assert packet['shoulder_interpolation_enabled'] is enabled
        assert packet['received_ns'] == 123 and packet['q'] == [0.]*31
        assert panel.shoulder_interpolation.label == ('어깨 추종 보간: ON' if enabled else '어깨 추종 보간: OFF')
        assert session.process is None


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
def test_explicit_ready_idle_and_active_both_modes(tmp_path,mode):
    from test_walk_low_session import packet
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    calls=[]
    target=s.walk if mode=='WALK_LOW' else s.hoist
    target.start=lambda p,**kw:calls.append(kw)
    p=packet(mode=mode,other_writer=mode=='WALK_LOW')
    p['robot']['input_lowcmd_hz']=0
    s.ready_move(p)
    assert s.active is target
    assert calls==[{'run_ready':True} if mode=='WALK_LOW' else {'trial':'ready_tow3'}]
    target.process=SimpleNamespace(is_alive=lambda:True)
    target.tow3_control=lambda enabled:None
    target.action=lambda action,stamp:calls.append(action)
    s.ready_move(p)
    assert calls[-1]=='ready'


def test_left_a_pauses_arms_and_waist_without_global_stop(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.select_mode('보행 모드');calls=[]
    s.walk.tow3_control=lambda value:calls.append(('control',value))
    s.walk.action=lambda action,stamp:calls.append(('action',action))
    s.tow3_control(False)
    assert calls==[('control',False)]
    s.tow3_control(True)
    assert calls[-2:]==[('control',True),('action','tow3_reconnect')]


@pytest.mark.parametrize(('status','expected'),[
    ('WAIT_TOW3_ENABLE',True),
    ('TOW3_PAUSED',True),
    ('TOW3_CONTINUOUS_TRACKING',False),
])
def test_gui_right_c_fallback_mirrors_physical_toggle(status,expected):
    calls=[];gates=[]
    session=SimpleNamespace(snapshot=lambda:dict(status=status),
        tow3_control=lambda enabled:calls.append(enabled))
    panel=SimpleNamespace(session=session,
        real_buttons=SimpleNamespace(set_enabled=lambda enabled:gates.append(enabled)))
    ConsolePanel._request(panel,'tow3_right_c',{})
    assert calls==[expected]
    assert gates==[expected]


def test_gui_right_c_fallback_requires_existing_tow3_session():
    session=SimpleNamespace(snapshot=lambda:dict(status='READY_LOW'))
    panel=SimpleNamespace(session=session,
        real_buttons=SimpleNamespace(set_enabled=lambda enabled:None))
    with pytest.raises(RuntimeError,match='TOW3 연결'):
        ConsolePanel._request(panel,'tow3_right_c',{})


def test_gui_right_c_callback_request_and_physical_enable_dispatch_same_method(monkeypatch):
    now_ns=2_000_000_000;monkeypatch.setattr('igris_object_qp.console_panel.time.monotonic_ns',lambda:now_ns)
    calls=[]
    def session():
        return SimpleNamespace(active=SimpleNamespace(process=SimpleNamespace(is_alive=lambda:True)),
            pending=None,snapshot=lambda:dict(status='WAIT_TOW3_ENABLE'),
            tow3_control=lambda enabled:calls.append(enabled),heartbeat=lambda:None,
            tow3_input=lambda *args:None)
    physical=diagnostic_panel(session());physical.real_buttons.events.put((True,now_ns-20))
    physical.update(None,.05)
    gui=diagnostic_panel(session());gui._enqueue('tow3_right_c');gui.update(None,.05)
    assert calls==[True,True]
    physical_row=next(row for row in physical.button_diagnostics.rows
                      if row['event']=='dispatch' and row['origin']=='physical')
    gui_row=next(row for row in gui.button_diagnostics.rows
                 if row['event']=='dispatch' and row['origin']=='gui')
    assert physical_row['result']==gui_row['result']=='success'
    assert physical_row['request']=='tow3_enable' and gui_row['request']=='tow3_right_c'
    assert physical_row['event_age_ns']==20 and gui_row['event_age_ns']==0


def test_physical_action_no_session_and_request_failure_are_observed(monkeypatch):
    monkeypatch.setattr('igris_object_qp.console_panel.time.monotonic_ns',lambda:2_000_000_000)
    panel=diagnostic_panel(None);panel.real_buttons.actions.put(('ready',1_999_999_900))
    panel.update(None,.05)
    assert any(row['result']=='ignored' and row['reason']=='no_session'
               for row in panel.button_diagnostics.rows)
    failing=SimpleNamespace(active=SimpleNamespace(process=SimpleNamespace(is_alive=lambda:True)),
        pending='command',snapshot=lambda:dict(status='TOW3_PAUSED'),
        tow3_control=lambda enabled:(_ for _ in ()).throw(RuntimeError('dispatch failed')),
        heartbeat=lambda:None,tow3_input=lambda *args:None)
    panel=diagnostic_panel(failing);panel.requests.put(('tow3_enable','physical',1_999_999_800))
    panel.update(None,.05)
    assert panel.error=='dispatch failed'
    row=panel.button_diagnostics.rows[-1]
    assert row['result']=='failure' and row['event_age_ns']==200
    assert row['pending']=='command' and row['status']=='TOW3_PAUSED'


def test_physical_action_exception_is_logged_and_still_raised(monkeypatch):
    monkeypatch.setattr('igris_object_qp.console_panel.time.monotonic_ns',lambda:2_000_000_000)
    session=SimpleNamespace(active=SimpleNamespace(process=SimpleNamespace(is_alive=lambda:True)),
        pending=None,snapshot=lambda:dict(status='WAIT_TOW3_ENABLE'),
        action=lambda action,stamp:(_ for _ in ()).throw(RuntimeError('action failed')),
        heartbeat=lambda:None,tow3_input=lambda *args:None)
    panel=diagnostic_panel(session);panel.real_buttons.actions.put(('ready',1_999_999_900))
    with pytest.raises(RuntimeError,match='action failed'):panel.update(None,.05)
    row=panel.button_diagnostics.rows[-1]
    assert row['request']=='ready' and row['result']=='failure' and row['event_age_ns']==100


def test_gate_context_records_only_input_transitions_and_block_reason():
    panel=diagnostic_panel(None)
    contexts=[
        dict(session_present=False,process_alive=False,pending=None,status='READ_ONLY',active=False),
        dict(session_present=True,process_alive=False,pending=None,status='WAIT_TOW3_ENABLE',active=False),
        dict(session_present=True,process_alive=True,pending='command',status='WAIT_TOW3_ENABLE',active=False),
        dict(session_present=True,process_alive=True,pending=None,status='FAULT',active=False),
        dict(session_present=True,process_alive=True,pending=None,status='WAIT_TOW3_ENABLE',active=True),
    ]
    for context in contexts:panel._record_gate_context(**context)
    panel._record_gate_context(**contexts[-1])
    rows=[row for row in panel.button_diagnostics.rows if row['event']=='gate_context']
    assert [row['reason'] for row in rows]==[
        'no_session','process_not_alive','pending','status_not_tow3','active']
    assert len(rows)==5 and rows[-1]['status']=='WAIT_TOW3_ENABLE' and rows[-1]['active'] is True
    assert 'gate=active' not in panel._gate_context_text
    assert panel._gate_context_text.startswith('active;')


def test_stale_enable_expires_but_pause_dispatches_without_expiry(monkeypatch):
    monkeypatch.setattr('igris_object_qp.console_panel.time.monotonic_ns',lambda:2_000_000_000)
    calls=[]
    session=SimpleNamespace(active=SimpleNamespace(process=SimpleNamespace(is_alive=lambda:True)),
        pending=None,snapshot=lambda:dict(status='TOW3_CONTINUOUS_TRACKING'),
        tow3_control=lambda enabled:calls.append(enabled),heartbeat=lambda:None,
        tow3_input=lambda *args:None)
    panel=diagnostic_panel(session)
    panel.real_buttons.events.put((True,1_000_000_000))
    panel.real_buttons.events.put((False,1_000_000_000))
    panel.update(None,.05)
    assert calls==[False]
    dispatch=[row for row in panel.button_diagnostics.rows if row['event']=='dispatch']
    assert [(row['request'],row['result'],row['reason']) for row in dispatch]==[
        ('tow3_enable','rejected','expired'),
        ('tow3_pause','success','session_method_returned'),
    ]


def test_walk_mailbox_receives_mapped_tow3_input_only(tmp_path):
    import json
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.select_mode('보행 모드');s.walk.directory=tmp_path
    s.tow3_input([.2]*31,123,[0.]*6)
    packet=json.loads((tmp_path/'tow3_input.json').read_text())
    assert packet==dict(q=[.2]*31,received_ns=123,axes=[0.]*6,shoulder_interpolation_enabled=True)


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
def test_tow_connect_waits_for_left_a_in_both_modes(tmp_path,mode):
    from test_walk_low_session import packet
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    calls=[]
    target=s.walk if mode=='WALK_LOW' else s.hoist
    target.start=lambda p,**kw:calls.append(('start',kw))
    p=packet(mode=mode,other_writer=mode=='WALK_LOW')
    p['robot']['input_lowcmd_hz']=0
    s.connect_tow(p)
    assert s.active is target
    assert calls==[('start',{} if mode=='WALK_LOW' else {'trial':'resume'})]
    target.process=SimpleNamespace(is_alive=lambda:True)
    target.snapshot=lambda:dict(status='WAIT_TOW3_ENABLE')
    target.tow3_control=lambda enabled:calls.append(('enable',enabled))
    target.action=lambda action,stamp:calls.append(('action',action))
    for _ in range(3):s.heartbeat()
    assert len(calls)==1  # Worker ready never automatically starts tracking.
    s.tow3_control(True)  # Physical right C.
    assert calls[-2:]==[('enable',True),('action','tow3_reconnect')]
    s.connect_tow(p)  # Repeated GUI connection holds arms, never resumes.
    assert calls[-1]==('action','arm_hold_on')
    assert all(item!=('action','ready') for item in calls)


def test_tow_connect_rejects_non_low_mode(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    with pytest.raises(RuntimeError):s.connect_tow(dict(robot=dict(mode='STOP')))
    assert s.hoist.process is None and s.walk.process is None


def test_walk_ground_confirmation_only_gates_standby_transition():
    from igris_object_qp.console_panel import (walk_low_activation_ready,
                                                walk_low_transition_ready)
    def packet(mode):
        robot=dict(fresh=True,real=True,mode=mode,initialized=True,torque_on=True,
            estop=False,other_writer=False,home_progress=1,need_to_go_home=False)
        return dict(kind='READ_ONLY',ipc_age_s=.1,robot=robot)
    standby=packet('WALK_HIGH_MOTION_STANDBY')
    active=packet('WALK_LOW')
    assert walk_low_transition_ready(standby)
    assert not walk_low_transition_ready(active)
    assert walk_low_activation_ready(standby,True,True)
    assert not walk_low_activation_ready(standby,False,True)
    assert not walk_low_activation_ready(standby,True,False)
    assert not walk_low_activation_ready(active,True,True)
    for key,value in (('fresh',False),('real',False),('torque_on',False),
                      ('estop',True),('other_writer',True)):
        changed=packet('WALK_HIGH_MOTION_STANDBY');changed['robot'][key]=value
        assert not walk_low_activation_ready(changed,True,True)
    changed=packet('WALK_HIGH_MOTION_STANDBY');changed['ipc_age_s']=.51
    assert not walk_low_activation_ready(changed,True,True)


def test_walk_low_confirmation_is_client_local_and_single_use():
    confirmation=WalkLowConfirmation();calls=[]
    assert not confirmation.request(SimpleNamespace(client=None,client_id=None),calls.append)
    assert calls==[]

    first=confirmation_event(1)
    assert confirmation.request(first,calls.append)
    assert calls==[]
    modal_button(first,'취소').callback(first)
    assert calls==[] and first.client.gui.modals[-1].closed

    confirmation.request(first,calls.append)
    old_execute=modal_button(first,'실행')
    confirmation.request(first,calls.append)
    assert first.client.gui.modals[-2].closed
    old_execute.callback(first)
    assert calls==[]
    execute=modal_button(first,'실행')
    execute.callback(first);execute.callback(first)
    assert len(calls)==1 and calls[0]['client_id']==1
    assert confirmation.consume(calls[0])
    assert not confirmation.consume(calls[0])

    second=confirmation_event(2)
    confirmation.request(second,calls.append)
    assert len(second.client.gui.modals)==1 and len(first.client.gui.modals)==3
    confirmation.disconnect(second.client)
    modal_button(second,'실행').callback(second)
    assert len(calls)==1

    third=confirmation_event(3)
    confirmation.request(third,calls.append)
    modal_button(third,'실행').callback(first)
    assert len(calls)==1  # Another browser cannot consume this confirmation.
    modal_button(third,'실행').callback(third)
    assert len(calls)==2 and calls[-1]['client_id']==3


def test_closed_modal_saved_execute_callback_cannot_authorize():
    confirmation=WalkLowConfirmation();requests=[];event=confirmation_event(31)
    confirmation.request(event,requests.append)
    execute=modal_button(event,'실행');event.client.gui.modals[-1].close()
    execute.callback(event)
    assert requests==[]


def test_walk_low_confirmation_text_and_dismissal_do_not_dispatch():
    confirmation=WalkLowConfirmation();calls=[];event=confirmation_event(7)
    confirmation.request(event,calls.append)
    modal=event.client.gui.modals[-1]
    text=' '.join(modal.markdown)
    assert modal.title=='WALK_LOW 전환 확인'
    assert '제조사 보행 정책' in text and 'TOW3 연결은' in text
    assert {button.label for button in modal.buttons}=={'취소','실행'}
    # Browser-side X dismissal invokes no server button callback.
    assert calls==[]
    confirmation.disconnect(7)
    assert calls==[]


def test_console_layout_and_callbacks_are_inert():
    from igris_object_qp.gui_waist_jog import (GuiWaistJog,LEFT_DIRECTION,RIGHT_DIRECTION,
        SOURCE_GUI,SOURCE_JOYSTICK,scoped_button_row_css)
    source=Path(__file__).parents[1]/'src/igris_object_qp/console_panel.py'
    tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    block=next(n for n in init.body if isinstance(n,ast.With))
    panel=SimpleNamespace(session=None,requests=SimpleQueue(),
                          walk_low_confirmation=WalkLowConfirmation());gui=Gui()
    panel._enqueue=ConsolePanel._enqueue.__get__(panel)
    exec(compile(ast.Module(body=[block],type_ignores=[]),str(source),'exec'),
         dict(self=panel,server=SimpleNamespace(gui=gui),profile='test.toml',xml='xml',log_dir=None,mock=False,Path=Path,
              allow_walk_steps=False,
              __name__='igris_object_qp.console_panel',__package__='igris_object_qp',
              GuiWaistJog=GuiWaistJog,LEFT_DIRECTION=LEFT_DIRECTION,RIGHT_DIRECTION=RIGHT_DIRECTION,
              SOURCE_GUI=SOURCE_GUI,SOURCE_JOYSTICK=SOURCE_JOYSTICK,
              scoped_button_row_css=scoped_button_row_css,
              mode_guidance=mode_guidance,
              ))
    assert panel.requests.empty()
    ready_buttons=[h for h in gui.items if h.kind=='add_button' and h.path==panel.ready_button.path]
    assert ready_buttons[ready_buttons.index(panel.ready_button)+1] is panel.pre_grasp_button
    assert ready_buttons[ready_buttons.index(panel.ready_button)+2] is panel.post_grasp_button
    assert panel.pre_grasp_button.disabled
    panel.pre_grasp_button.callback(None)
    assert panel.requests.get()[:2]==('pre_grasp_pose','gui')
    assert panel.post_grasp_button.disabled
    panel.post_grasp_button.callback(None)
    assert panel.requests.get()[:2]==('post_grasp_pose','gui')
    assert panel.walk_steps.allowed is False
    assert panel.walk_steps.session.process is None
    assert '🚶 한 걸음' in panel.walk_steps.enable_button.path
    assert all(button.disabled for button in panel.walk_steps.buttons.values())
    assert panel.mode_guide.label==mode_guidance('호이스트')[0]
    assert panel.hold_guide.label==mode_guidance('호이스트')[1]
    assert 'Ready' in panel.mode_guide.path
    for name,request in [('home_button','initialize_home'),('low_button','start_mode'),
                         ('lowcmd_stop','stop_lowcmd'),('lowcmd_resume','resume_lowcmd'),
                         ('reconnect','reconnect'),('arm_hold','arm_hold'),
                         ('joint_hold','joint_hold'),('end_button','end')]:
        handle=getattr(panel,name)
        assert '🎮 조작' in handle.path
        handle.callback(None);item=panel.requests.get()
        assert item[:2] == (request,'gui') and isinstance(item[2],int)
    panel.walk_low_button.callback(SimpleNamespace(client=None,client_id=None))
    assert panel.requests.empty()  # No programmatic/no-client confirmation bypass.
    assert panel.walk_low_button.label=='WALK_LOW 전환'
    assert panel.walk_low_button.options['visible'] is False
    assert 'Ready' in panel.walk_low_button.path
    event=confirmation_event(11);panel.walk_low_button.callback(event)
    assert panel.requests.empty()
    modal_button(event,'실행').callback(event)
    queued=panel.requests.get()
    assert queued[0]['command']=='activate_walk_low' and queued[1]=='gui'
    assert '🎮 조작' in panel.right_c_fallback.path
    panel.right_c_fallback.callback(None)
    assert panel.requests.get()[:2] == ('tow3_right_c','gui')
    assert panel.waist_source.value=='조이스틱'
    assert panel.waist_left.label=='◀ 왼쪽' and panel.waist_right.label=='오른쪽 ▶'
    assert panel.waist_left.hold_callback_hz==panel.waist_right.hold_callback_hz==20.0
    assert panel.waist_left.disabled and panel.waist_right.disabled
    assert '⚙️ 고급' in panel.age.path
    assert '⚙️ 고급' in panel.shoulder_interpolation.path
    assert panel.shoulder_interpolation.disabled
    assert panel.shoulder_interpolation.label == '어깨 추종 보간: ON'
    panel.shoulder_interpolation.callback(None)
    assert panel.requests.get()[:2] == ('toggle_shoulder_interpolation','gui')
    assert '⚙️ 고급' in panel.button_state.path
    assert panel.button_state.options['disabled'] is True
    assert panel.button_reason.options['disabled'] is True
    assert panel.button_log.options['disabled'] is True
    assert '⚙️ 고급' in panel.telemetry_recorder.start_button.path
    assert not any('관절 / 추정 토크 상세' in h.label for h in gui.items)
    assert not any('DDS / QP' in h.label for h in gui.items)
    assert panel.load_panel.session is None
    assert '⚙️ 고급' in panel.load_panel.apply.path
    assert '📊 모니터링' in panel.upper_monitor.status.path
    raw_label='TOW3 입력 · 원본 DDS (읽기 전용)'
    raw_folder=next(item for item in gui.items if item.kind=='add_folder' and item.label==raw_label)
    assert raw_folder.options['expand_by_default'] is False
    monitoring_root=[item for item in gui.items if item.path==raw_folder.path]
    assert monitoring_root[-1] is raw_folder
    for field in (panel.tow3_monitor.status,panel.tow3_monitor.yaw_stick,
                  panel.tow3_monitor.waist,panel.tow3_monitor.left,panel.tow3_monitor.right):
        assert field.path==(*raw_folder.path,raw_label)
    raw_note=next(item for item in gui.items if item.kind=='add_markdown'
                  and item.label.startswith('표시는 보정 전 TOW3 수신값입니다.'))
    assert raw_note.path==(*raw_folder.path,raw_label)
    assert gui.items.index(panel.upper_monitor.status)<gui.items.index(raw_folder)


def test_mode_guidance_switches_both_ways_without_requests_or_redundant_updates():
    class Markdown:
        def __init__(self):self._content='';self.writes=0
        @property
        def content(self):return self._content
        @content.setter
        def content(self,value):self._content=value;self.writes+=1
    panel=SimpleNamespace(mode=SimpleNamespace(value='호이스트'),
        mode_guide=Markdown(),hold_guide=Markdown(),requests=SimpleQueue())
    for mode in ('호이스트','보행 모드','호이스트'):
        panel.mode.value=mode
        ConsolePanel._refresh_mode_guidance(panel)
        assert (panel.mode_guide.content,panel.hold_guide.content)==mode_guidance(mode)
        assert panel.requests.empty()
        writes=(panel.mode_guide.writes,panel.hold_guide.writes)
        ConsolePanel._refresh_mode_guidance(panel)
        assert (panel.mode_guide.writes,panel.hold_guide.writes)==writes
    hoist,hoist_hold=mode_guidance('호이스트')
    walking,walking_hold=mode_guidance('보행 모드')
    assert 'Walk Standby' not in hoist and 'WALK_LOW 전환' not in hoist
    assert 'READY는 선택 동작' in hoist and 'READY는 선택 동작' in walking
    assert walking.index('Walk Standby')<walking.index('바닥에 내려')<walking.index('WALK_LOW 전환')
    assert walking.index('확인 창')<walking.index('WALK_LOW TOW3 연결')
    assert '보행 정책에도 개입' in walking_hold and '전신' in hoist_hold
    assert all('물리 E-stop이 아니며' in text for text in (hoist_hold,walking_hold))
    assert all('모드 선택만으로 로봇 모드가 바뀌지는 않습니다' in text for text in (hoist,walking))


def test_diagnostic_gui_refresh_is_inside_existing_ten_hz_path():
    source=Path(__file__).parents[1]/'src/igris_object_qp/console_panel.py'
    tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ConsolePanel')
    update=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='update')
    early=next(i for i,node in enumerate(update.body)
               if isinstance(node,ast.If) and 'now - self.last < 0.1' in ast.unparse(node.test))
    refresh=next(i for i,node in enumerate(update.body) if '_refresh_button_diagnostics' in ast.unparse(node))
    gate=next(i for i,node in enumerate(update.body) if '_record_gate_context' in ast.unparse(node))
    assert early < gate < refresh
    guidance=next(i for i,node in enumerate(update.body) if '_refresh_mode_guidance' in ast.unparse(node))
    assert early < guidance


def test_confirmations_enforced_in_callback_not_only_disabled_ui():
    calls=[]
    session=SimpleNamespace(mode='호이스트',initialize_home=lambda p:calls.append('home'),
        start_mode=lambda p:calls.append('low'),stop=lambda:calls.append('stop'))
    panel=SimpleNamespace(session=session,mode=SimpleNamespace(value='호이스트'),home_confirm=SimpleNamespace(value=False),
        clear_confirm=SimpleNamespace(value=False),ground_confirm=SimpleNamespace(value=False),
        end_confirm=SimpleNamespace(value=False),real_buttons=SimpleNamespace(set_active=lambda x:None))
    for request in ('initialize_home','start_mode','end'):
        with pytest.raises(RuntimeError):ConsolePanel._request(panel,request,{})
    assert not calls
    panel.home_confirm.value=True;ConsolePanel._request(panel,'initialize_home',{})
    assert calls==['home'] and not panel.home_confirm.value
    panel.clear_confirm.value=True;session.mode='보행 모드'
    state=dict(fresh=True,real=True,initialized=True,torque_on=True,estop=False,
        other_writer=False,home_progress=1,need_to_go_home=False)
    standby=dict(kind='READ_ONLY',ipc_age_s=.1,robot={**state,'mode':'WALK_HIGH_MOTION_STANDBY'})
    ConsolePanel._request(panel,'start_mode',standby)
    panel.ground_confirm.value=False;panel.clear_confirm.value=True
    active=dict(kind='READ_ONLY',ipc_age_s=.1,robot={**state,'mode':'WALK_LOW'})
    ConsolePanel._request(panel,'start_mode',active)
    panel.end_confirm.value=True;ConsolePanel._request(panel,'end',{})


def test_initial_preparation_does_not_enter_low_or_publish():
    calls=[]
    robot=SimpleNamespace(status=lambda:dict(fresh=True,real=True,estop=False,
        other_writer=False,input_lowcmd_hz=0,mode='STOP'),initialize=lambda:calls.append('initialize'),
        hold_position=lambda:calls.append('hold'))
    assert execute_console_command(robot,'initialize_home')=='HOME_READY'
    assert calls==['initialize']
    assert execute_console_command(robot,'joint_hold')=='JOINT_HOLD_REQUESTED'
    assert calls==['initialize','hold']
    with pytest.raises(ValueError):execute_console_command(robot,'bad')
    assert calls==['initialize','hold']


def test_joint_hold_waits_for_sender_exit_before_service(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    alive=[True];calls=[]
    s.hoist.process=SimpleNamespace(is_alive=lambda:alive[0])
    s.hoist.directory=tmp_path/'hoist';s.hoist.directory.mkdir()
    s._launch=lambda command:calls.append(command)
    s.joint_hold()
    assert (s.hoist.directory/'stop').exists()
    s.heartbeat();assert calls==[]
    alive[0]=False;s.heartbeat()
    assert calls==['joint_hold']


def test_mode_selection_cannot_change_live_owner(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.hoist.process=SimpleNamespace(is_alive=lambda:True)
    with pytest.raises(RuntimeError):s.select_mode('보행 모드')
    assert s.mode=='호이스트'


def test_old_walk_attach_rejects_standby_and_never_transitions(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.select_mode('보행 모드');calls=[]
    s.walk.start=lambda packet,**kw:calls.append(kw)
    packet=dict(kind='READ_ONLY',ipc_age_s=0,robot=dict(fresh=True,real=True,
        estop=False,other_writer=False,initialized=True,torque_on=True,
        mode='WALK_HIGH_MOTION_STANDBY',home_progress=1,need_to_go_home=False))
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):s.start_mode(packet)
    assert calls==[]
    assert s.hoist.process is None
    packet['robot']['mode']='WALK_LOW';packet['robot']['other_writer']=True
    s.start_mode(packet)
    assert calls==[{}]


def test_hoist_low_button_skips_ready(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    calls=[];s.hoist.start=lambda packet,**kw:calls.append(kw)
    packet=dict(robot=dict(mode='HIGH_MOTION_STANDBY',home_progress=1,need_to_go_home=False))
    s.start_mode(packet)
    assert calls==[dict(prepare='current',trial='resume')]
    packet['robot']['mode']='LOW';s.start_mode(packet)
    assert calls[-1]==dict(trial='resume')


def test_walk_low_rejects_home_without_standby(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.select_mode('보행 모드');calls=[]
    s.walk.start=lambda *a,**kw:calls.append(kw)
    packet=dict(kind='READ_ONLY',ipc_age_s=0,robot=dict(fresh=True,real=True,
        estop=False,other_writer=False,initialized=True,torque_on=True,
        mode='HIGH_MOTION_STANDBY',home_progress=1,need_to_go_home=False))
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):s.start_mode(packet)
    assert not calls


def eligible_walk_standby_packet():
    return dict(kind='READ_ONLY',ipc_age_s=.1,robot=dict(fresh=True,real=True,
        estop=False,other_writer=False,initialized=True,torque_on=True,
        mode='WALK_HIGH_MOTION_STANDBY',home_progress=1,need_to_go_home=False))


def test_walk_low_activation_public_handler_revalidates_selection_checks_and_state(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.select_mode('보행 모드');launched=[];s._launch=lambda command:launched.append(command)
    panel=SimpleNamespace(session=s,mode=SimpleNamespace(value='보행 모드'),
        clear_confirm=SimpleNamespace(value=True),ground_confirm=SimpleNamespace(value=True),
        walk_low_confirmation=WalkLowConfirmation())
    packet=eligible_walk_standby_packet()
    request,_=confirmed_walk_request(panel.walk_low_confirmation,40)
    ConsolePanel._request(panel,request,packet)
    assert launched==['activate_walk_low']
    assert not panel.clear_confirm.value and not panel.ground_confirm.value

    for lost in ('selection','clear','ground','state'):
        panel.mode.value='보행 모드';s.mode='보행 모드'
        panel.clear_confirm.value=True;panel.ground_confirm.value=True
        changed=eligible_walk_standby_packet()
        if lost=='selection':panel.mode.value='호이스트'
        elif lost=='clear':panel.clear_confirm.value=False
        elif lost=='ground':panel.ground_confirm.value=False
        else:changed['robot']['mode']='STOP'
        request,_=confirmed_walk_request(panel.walk_low_confirmation,41)
        with pytest.raises(RuntimeError):ConsolePanel._request(panel,request,changed)
    assert launched==['activate_walk_low']

    s.command_process=SimpleNamespace(is_alive=lambda:True)
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):
        s.activate_walk_low(eligible_walk_standby_packet())
    assert launched==['activate_walk_low']


def test_confirmation_queue_is_revalidated_after_gate_changes(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.select_mode('보행 모드');launched=[];s._launch=lambda command:launched.append(command)
    panel=SimpleNamespace(session=s,requests=SimpleQueue(),mode=SimpleNamespace(value='보행 모드'),
        clear_confirm=SimpleNamespace(value=True),ground_confirm=SimpleNamespace(value=True),
        walk_low_confirmation=WalkLowConfirmation())
    panel._enqueue=ConsolePanel._enqueue.__get__(panel)
    event=confirmation_event(19)
    panel.walk_low_confirmation.request(event,panel._enqueue)
    modal_button(event,'실행').callback(event)
    request=panel.requests.get()[0]
    panel.ground_confirm.value=False
    with pytest.raises(RuntimeError,match='바닥 지지'):
        ConsolePanel._request(panel,request,eligible_walk_standby_packet())
    assert launched==[]


def test_confirmed_request_is_revoked_by_disconnect_and_raw_or_duplicate_rejected(tmp_path):
    root=Path(__file__).parents[1]
    s=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    s.select_mode('보행 모드');launched=[];s._launch=lambda command:launched.append(command)
    panel=SimpleNamespace(session=s,mode=SimpleNamespace(value='보행 모드'),
        clear_confirm=SimpleNamespace(value=True),ground_confirm=SimpleNamespace(value=True),
        walk_low_confirmation=WalkLowConfirmation())

    request,event=confirmed_walk_request(panel.walk_low_confirmation,51)
    panel.walk_low_confirmation.disconnect(event.client)
    with pytest.raises(RuntimeError,match='만료'):
        ConsolePanel._request(panel,request,eligible_walk_standby_packet())
    with pytest.raises(RuntimeError,match='확인창'):
        ConsolePanel._request(panel,'activate_walk_low',eligible_walk_standby_packet())

    request,_=confirmed_walk_request(panel.walk_low_confirmation,52)
    ConsolePanel._request(panel,request,eligible_walk_standby_packet())
    assert launched==['activate_walk_low']
    panel.clear_confirm.value=True;panel.ground_confirm.value=True
    with pytest.raises(RuntimeError,match='만료'):
        ConsolePanel._request(panel,request,eligible_walk_standby_packet())
    assert launched==['activate_walk_low']


def test_confirmed_request_is_revoked_by_replacement_and_confirmation_close():
    confirmation=WalkLowConfirmation()
    old,event=confirmed_walk_request(confirmation,61)
    confirmation.request(event,lambda _request:None)
    assert not confirmation.consume(old)

    queued,_=confirmed_walk_request(confirmation,62)
    confirmation.close()
    assert not confirmation.consume(queued)


def test_walk_low_command_worker_reports_observed_success_and_fault(tmp_path,monkeypatch):
    import igris_object_qp.walk_low_authority as authority
    events=[]
    class FakePolicy:
        def __init__(self,**_kwargs):pass
        def __enter__(self):events.append('connect');return self
        def __exit__(self,*_args):events.append('detach_overlay')
        def status(self):return dict(fresh=True)
        def activate_from_standby(self, *, standby_completed=False):
            events.extend(('walk','wait_walk_low'))
            return dict(fresh=True,mode='WALK_LOW')
    monkeypatch.setattr(authority,'PolicyOwnedWalkRobot',FakePolicy)
    success=tmp_path/'success';success.mkdir()
    _command_worker(success,'walk.toml','xml','activate_walk_low')
    assert read_packet(success/'status.json')['status']=='WALK_LOW_READY'
    assert events==['connect','walk','wait_walk_low','detach_overlay']
    assert not any(name in events for name in ('low','publish','hold','stop','torque','preset'))

    class FaultPolicy(FakePolicy):
        def activate_from_standby(self, *, standby_completed=False):raise RuntimeError('telemetry did not reach WALK_LOW')
    monkeypatch.setattr(authority,'PolicyOwnedWalkRobot',FaultPolicy)
    fault=tmp_path/'fault';fault.mkdir()
    _command_worker(fault,'walk.toml','xml','activate_walk_low')
    status=read_packet(fault/'status.json')
    assert status['status']=='FAULT' and 'telemetry did not reach WALK_LOW' in status['error']

    class ReceiptOnlyPolicy(FakePolicy):
        def activate_from_standby(self, *, standby_completed=False):return dict(fresh=True,mode='WALK_HIGH_MOTION_STANDBY')
    monkeypatch.setattr(authority,'PolicyOwnedWalkRobot',ReceiptOnlyPolicy)
    receipt=tmp_path/'receipt';receipt.mkdir()
    _command_worker(receipt,'walk.toml','xml','activate_walk_low')
    status=read_packet(receipt/'status.json')
    assert status['status']=='FAULT' and 'telemetry confirmation failed' in status['error']


def completed_standby_session(tmp_path, status='WALK_STANDBY_READY'):
    root=Path(__file__).parents[1]
    session=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    session.select_mode('보행 모드')
    session.command_directory=tmp_path/'standby'
    session.command_directory.mkdir()
    write_packet(session.command_directory/'status.json',dict(status=status,at=100.))
    return session


@pytest.mark.parametrize('mode', ['HIGH_MOTION_STANDBY','WALK_HIGH_MOTION_STANDBY'])
def test_both_standby_dialects_pass_gui_and_session_after_preset(tmp_path,mode):
    from igris_object_qp.console_panel import walk_low_activation_ready,walk_low_transition_ready
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet();packet['robot']['mode']=mode
    completed=session.walk_standby_completed(packet)
    assert completed
    assert walk_low_transition_ready(packet,standby_completed=completed)
    assert walk_low_activation_ready(packet,True,True,standby_completed=completed)
    for clear,ground in ((False,True),(True,False)):
        assert not walk_low_activation_ready(packet,clear,ground,standby_completed=completed)
    panel=SimpleNamespace(session=session,mode=SimpleNamespace(value='보행 모드'),
        clear_confirm=SimpleNamespace(value=True),ground_confirm=SimpleNamespace(value=True),
        walk_low_confirmation=WalkLowConfirmation())
    calls=[];session._launch=lambda command:calls.append(command)
    request,_=confirmed_walk_request(panel.walk_low_confirmation)
    ConsolePanel._request(panel,request,packet)
    assert calls==['activate_walk_low']
    assert not panel.ground_confirm.value and not panel.clear_confirm.value


@pytest.mark.parametrize('status', ['HOME_READY','WALK_STANDBY','CONNECTING','FAULT'])
def test_home_dialect_requires_completed_standby_not_a_request_or_home(tmp_path,status):
    from igris_object_qp.console_panel import walk_low_transition_ready
    session=completed_standby_session(tmp_path,status)
    packet=eligible_walk_standby_packet();packet['robot']['mode']='HIGH_MOTION_STANDBY'
    assert not session.walk_standby_completed(packet)
    assert not walk_low_transition_ready(packet)
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):
        session.activate_walk_low(packet)
    assert session.command_process is None


def test_new_console_does_not_recover_historical_standby_receipt(tmp_path):
    old=completed_standby_session(tmp_path)
    fresh=ConsoleSession(old.hoist.profile,'xml',tmp_path,{})
    fresh.select_mode('보행 모드')
    packet=eligible_walk_standby_packet();packet['robot']['mode']='HIGH_MOTION_STANDBY'
    assert not fresh.walk_standby_completed(packet)
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):
        fresh.activate_walk_low(packet)
    assert fresh.command_process is None


@pytest.mark.parametrize('key,value', [('fresh',False),('real',False),('initialized',False),
    ('torque_on',False),('estop',True),('other_writer',True),
    ('need_to_go_home',True),('home_progress',.5),('mode','STOP')])
def test_standby_receipt_does_not_override_live_safety_checks(tmp_path,key,value):
    from igris_object_qp.console_panel import walk_low_transition_ready
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet();packet['robot']['mode']='HIGH_MOTION_STANDBY'
    packet['robot'][key]=value
    assert not walk_low_transition_ready(packet,standby_completed=True)
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):
        session.activate_walk_low(packet)
    assert session.command_process is None


def test_standby_receipt_does_not_override_stale_ipc_or_busy_worker(tmp_path):
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet();packet['robot']['mode']='HIGH_MOTION_STANDBY'
    packet['ipc_age_s']=.51
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):session.activate_walk_low(packet)
    packet['ipc_age_s']=.1
    session.command_process=SimpleNamespace(is_alive=lambda:True)
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):session.activate_walk_low(packet)


def test_observed_departure_revokes_old_preset_even_after_return_to_home(tmp_path):
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet();packet['robot']['mode']='STOP'
    # A monitor snapshot older than the completion must not revoke it.
    packet['at']=99.
    assert not session.walk_standby_completed(packet)
    assert not session._standby_invalidated
    packet['at']=101.
    assert not session.walk_standby_completed(packet)
    packet['robot']['mode']='HIGH_MOTION_STANDBY'
    assert not session.walk_standby_completed(packet)
    with pytest.raises(RuntimeError,match='WALK_LOW 전환'):session.activate_walk_low(packet)


def test_end_revokes_completed_preset(tmp_path):
    session=completed_standby_session(tmp_path)
    assert session.walk_standby_completed(eligible_walk_standby_packet())
    assert session.walk_standby_completed()
    session.stop()
    assert not session.walk_standby_completed()


def test_delayed_precompletion_source_does_not_revoke_new_standby_receipt(tmp_path):
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet()
    # New IPC snapshot, but its RobotState still predates preset completion.
    packet['at']=100.2
    packet['robot'].update(mode='HIGH_MOTION_ACTIVE',
        snapshot_ages_s={'robotstate':.3,'status':.01})
    assert not session.walk_standby_completed(packet)
    assert not session._standby_invalidated
    packet['at']=100.4
    packet['robot'].update(mode='HIGH_MOTION_STANDBY',
        snapshot_ages_s={'robotstate':.01,'status':.01})
    assert session.walk_standby_completed(packet)


def test_delayed_status_flags_do_not_revoke_new_standby_receipt(tmp_path):
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet();packet['at']=100.2
    packet['robot'].update(torque_on=False,
        snapshot_ages_s={'robotstate':.01,'status':.3})
    assert not session.walk_standby_completed(packet)
    assert not session._standby_invalidated
    # An actually new torque-OFF observation still invalidates the receipt.
    packet['robot']['snapshot_ages_s']['status']=.01
    assert not session.walk_standby_completed(packet)


def test_new_mode_departure_is_not_hidden_by_old_status_source(tmp_path):
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet();packet['at']=100.2
    packet['robot'].update(mode='STOP',
        snapshot_ages_s={'robotstate':.01,'status':.3})
    assert not session.walk_standby_completed(packet)
    assert session._standby_invalidated_reason=='RobotState mode=STOP'


@pytest.mark.parametrize('age',[None,float('nan'),float('inf')])
def test_unknown_source_time_does_not_revoke_receipt_or_bypass_live_guard(tmp_path,age):
    from igris_object_qp.console_panel import walk_low_activation_ready
    session=completed_standby_session(tmp_path)
    packet=eligible_walk_standby_packet();packet['at']=100.2
    packet['robot'].update(mode='HIGH_MOTION_ACTIVE',
        snapshot_ages_s={'robotstate':age,'status':.01})
    assert not session.walk_standby_completed(packet)
    assert not session._standby_invalidated
    assert not walk_low_activation_ready(packet,True,True,standby_completed=True)


def post_receipt_packet(**changes):
    packet=eligible_walk_standby_packet();packet['at']=100.2
    packet['robot']['snapshot_ages_s']={'robotstate':.01,'status':.01}
    packet['robot'].update(changes)
    return packet


def test_receipt_waits_through_active_progress_then_monitor_confirms(tmp_path):
    session=completed_standby_session(tmp_path)
    active=post_receipt_packet(mode='HIGH_MOTION_ACTIVE',home_progress=.177)
    assert not session.walk_standby_completed(active)
    assert not session._standby_invalidated
    converging=post_receipt_packet(mode='HIGH_MOTION_STANDBY',home_progress=.227)
    assert not session.walk_standby_completed(converging)
    assert not session._standby_invalidated
    done=post_receipt_packet(mode='HIGH_MOTION_STANDBY',home_progress=1)
    assert session.walk_standby_completed(done)
    assert session.walk_standby_completed()


@pytest.mark.parametrize('robot_age,status_age',[(.6,.6),(1.,1.)])
def test_profile_source_age_budgets_allow_valid_slow_monitor_samples(
        tmp_path,robot_age,status_age):
    session=completed_standby_session(tmp_path)
    packet=post_receipt_packet();packet['at']=102.
    packet['robot']['snapshot_ages_s']={
        'robotstate':robot_age,'status':status_age}
    packet['robot']['ages_s']={
        'robotstate':robot_age+.1,'status':status_age+.1,'lowstate':.1}
    assert session._standby_source_age_limits=={
        'robotstate':2.,'status':2.}
    assert session.walk_standby_completed(packet)


@pytest.mark.parametrize('change',[
    {'kind':'MOCK'},
    {'real':False},
    {'ipc_age_s':-.01},
    {'ipc_age_s':.51},
    {'ipc_age_s':float('nan')},
    {'ipc_age_s':float('inf')},
])
def test_bad_packet_authority_never_latches_monitor_confirmation(tmp_path,change):
    session=completed_standby_session(tmp_path)
    packet=post_receipt_packet()
    if 'real' in change:packet['robot']['real']=change['real']
    else:packet.update(change)
    assert not session.walk_standby_completed(packet)
    assert not session._standby_monitor_confirmed
    assert not session._standby_invalidated


def test_explicitly_missing_source_age_never_confirms_receipt(tmp_path):
    session=completed_standby_session(tmp_path)
    packet=post_receipt_packet()
    packet['robot']['snapshot_ages_s']={'robotstate':.01}
    assert not session.walk_standby_completed(packet)
    assert not session._standby_monitor_confirmed


@pytest.mark.parametrize('changes,reason',[
    ({'mode':'STOP'},'RobotState mode=STOP'),
    ({'mode':'IDLE'},'RobotState mode=IDLE'),
    ({'torque_on':False},'status torque_on=False'),
    ({'estop':True},'status estop=True'),
    ({'need_to_go_home':True},'status need_to_go_home=True'),
    ({'initialized':False},'status initialized=False'),
])
def test_fresh_explicit_invalidations_revoke_pending_receipt(tmp_path,changes,reason):
    session=completed_standby_session(tmp_path)
    assert not session.walk_standby_completed(post_receipt_packet(**changes))
    assert session._standby_invalidated_reason==reason


@pytest.mark.parametrize('changes',[{'mode':'STOP'},{'torque_on':False}])
def test_unrelated_stale_source_does_not_hide_fresh_revocation(tmp_path,changes):
    session=completed_standby_session(tmp_path)
    packet=post_receipt_packet(**changes)
    packet['robot']['fresh']=False
    packet['robot']['ages_s']={'lowstate':2.,'robotstate':.11,'status':.11}
    assert not session.walk_standby_completed(packet)
    assert session._standby_invalidated


@pytest.mark.parametrize('changes',[
    {'mode':'HIGH_MOTION_ACTIVE'},
    {'home_progress':.5},
])
def test_post_confirmation_departure_revokes_receipt(tmp_path,changes):
    session=completed_standby_session(tmp_path)
    assert session.walk_standby_completed(post_receipt_packet())
    assert not session.walk_standby_completed(post_receipt_packet(**changes))
    assert session._standby_invalidated


def test_no_packet_launch_uses_only_already_confirmed_receipt(tmp_path,monkeypatch):
    import igris_object_qp.console_session as module
    session=completed_standby_session(tmp_path);calls=[]
    class FakeProcess:
        def __init__(self,**kwargs):calls.append(kwargs)
        def start(self):pass
    monkeypatch.setattr(module.mp,'get_context',lambda name:SimpleNamespace(Process=FakeProcess))
    session._launch('activate_walk_low')
    assert calls[-1]['args'][-1] is False


def walk_gate_panel(session):
    panel=diagnostic_panel(session)
    panel.mode=SimpleNamespace(value='보행 모드')
    panel.clear_confirm=SimpleNamespace(value=True)
    panel.ground_confirm=SimpleNamespace(value=False,visible=False,disabled=True)
    panel.walk_low_button=SimpleNamespace(disabled=True,visible=False)
    panel.walk_low_state=SimpleNamespace(value='',visible=False)
    return panel


def test_walk_gate_recovers_after_old_source_and_explains_ground_checkbox(tmp_path):
    session=completed_standby_session(tmp_path);panel=walk_gate_panel(session)
    packet=eligible_walk_standby_packet();packet['at']=100.2
    packet['robot'].update(mode='HIGH_MOTION_ACTIVE',
        snapshot_ages_s={'robotstate':.3,'status':.01})
    panel._refresh_walk_low_gate(packet,busy=False,
        standby_completed=session.walk_standby_completed(packet))
    assert panel.walk_low_button.disabled and not panel.ground_confirm.visible
    assert panel.button_diagnostics.rows[-1]['reason']=='not_standby'
    packet['at']=100.4
    packet['robot'].update(mode='HIGH_MOTION_STANDBY',
        snapshot_ages_s={'robotstate':.01,'status':.01})
    panel._refresh_walk_low_gate(packet,busy=False,
        standby_completed=session.walk_standby_completed(packet))
    assert panel.ground_confirm.visible and not panel.ground_confirm.disabled
    assert panel.walk_low_button.disabled
    assert '바닥 지지 확인' in panel.walk_low_state.value
    panel.ground_confirm.value=True
    panel._refresh_walk_low_gate(packet,busy=False,
        standby_completed=session.walk_standby_completed(packet))
    assert not panel.walk_low_button.disabled
    assert panel.button_diagnostics.rows[-1]['reason']=='ready'
    # A changing age alone must not flood the diagnostic queue every frame.
    count=len(panel.button_diagnostics.rows);packet['ipc_age_s']=.2
    panel._refresh_walk_low_gate(packet,busy=False,standby_completed=True)
    assert len(panel.button_diagnostics.rows)==count
    assert session.command_process is None  # Updating GUI is command-free.


@pytest.mark.parametrize('key,value,reason',[
    ('fresh',False,'stale_telemetry'),('real',False,'real'),
    ('torque_on',False,'torque_on'),('initialized',False,'initialized'),
    ('estop',True,'estop'),('other_writer',True,'other_writer'),
    ('need_to_go_home',True,'home_unconfirmed'),('home_progress',.5,'home_unconfirmed'),
    ('mode','WALK_LOW','already_walk_low')])
def test_walk_gate_explains_unchanged_safety_blockers(tmp_path,key,value,reason):
    session=completed_standby_session(tmp_path);panel=walk_gate_panel(session)
    packet=eligible_walk_standby_packet();packet['robot'][key]=value
    panel.ground_confirm.value=True
    panel._refresh_walk_low_gate(packet,busy=False,standby_completed=True)
    assert panel.walk_low_button.disabled
    assert panel.button_diagnostics.rows[-1]['reason']==reason
    assert session.command_process is None


def test_walk_gate_explains_busy_stale_missing_receipt_and_read_only(tmp_path):
    session=completed_standby_session(tmp_path);panel=walk_gate_panel(session)
    packet=eligible_walk_standby_packet()
    panel.ground_confirm.value=True
    panel._refresh_walk_low_gate(packet,busy=True,standby_completed=True)
    assert panel.walk_low_button.disabled
    assert panel.button_diagnostics.rows[-1]['reason']=='busy'
    packet['ipc_age_s']=.51
    panel._refresh_walk_low_gate(packet,busy=False,standby_completed=True)
    assert panel.walk_low_button.disabled
    assert panel.button_diagnostics.rows[-1]['reason']=='stale_ipc'
    packet['ipc_age_s']=.1;packet['robot']['mode']='HIGH_MOTION_STANDBY'
    session._standby_invalidated_reason='RobotState mode=STOP'
    panel._refresh_walk_low_gate(packet,busy=False,standby_completed=False)
    assert panel.walk_low_button.disabled
    assert panel.button_diagnostics.rows[-1]['reason']=='missing_standby_receipt'
    assert 'RobotState mode=STOP' in panel.walk_low_state.value
    panel.session=None
    panel._refresh_walk_low_gate(packet,busy=False,standby_completed=True)
    assert panel.walk_low_button.disabled
    assert panel.button_diagnostics.rows[-1]['reason']=='read_only'
    panel.mode.value='호이스트'
    panel._refresh_walk_low_gate(packet,busy=False,standby_completed=True)
    assert not panel.walk_low_state.visible and not panel.walk_low_button.visible


def test_completed_receipt_crosses_spawn_boundary_before_directory_replacement(tmp_path,monkeypatch):
    import igris_object_qp.console_session as module
    session=completed_standby_session(tmp_path);old=session.command_directory
    calls=[]
    class FakeProcess:
        def __init__(self,**kwargs):calls.append(kwargs)
        def start(self):calls.append('start')
    monkeypatch.setattr(module.mp,'get_context',lambda name:SimpleNamespace(Process=FakeProcess))
    packet=eligible_walk_standby_packet();packet['robot']['mode']='HIGH_MOTION_STANDBY'
    session.activate_walk_low(packet)
    assert session.command_directory!=old
    assert calls[0]['target'] is _command_worker
    assert calls[0]['args'][3:]==('activate_walk_low',True)
    assert calls[1]=='start'
    assert not session.walk_standby_completed()


def test_worker_passes_completed_receipt_to_final_execution_gate(tmp_path,monkeypatch):
    import igris_object_qp.walk_low_authority as authority
    received=[]
    class FakePolicy:
        def __init__(self,**_kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*_args):pass
        def status(self):return dict(fresh=True)
        def activate_from_standby(self, *, standby_completed=False):
            received.append(standby_completed)
            return dict(fresh=True,mode='WALK_LOW')
    monkeypatch.setattr(authority,'PolicyOwnedWalkRobot',FakePolicy)
    _command_worker(tmp_path,'walk.toml','xml','activate_walk_low',True)
    assert received==[True]
    assert read_packet(tmp_path/'status.json')['status']=='WALK_LOW_READY'
