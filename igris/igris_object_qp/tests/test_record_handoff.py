"""Persistent sender IPC tests; no hardware or spawned robot workers."""
import time
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from igris_object_qp.console_panel import ConsolePanel
from igris_object_qp.real_tow3_buttons import RealTow3Buttons
from igris_object_qp.record_handoff import RecordHandoff
from igris_object_qp.simulator_ipc import read_packet, write_packet
from test_console_panel import diagnostic_panel
from test_record_motion import payload


class Session:
    def __init__(self, root, mode='LOW'):
        self.root, self.pending = root, None
        self.mode = '호이스트' if mode == 'LOW' else '보행 모드'
        self.alive, self.status = True, 'TOW3_CONTINUOUS_TRACKING'
        directory=root/'worker';directory.mkdir()
        self.active = SimpleNamespace(process=SimpleNamespace(is_alive=lambda:self.alive),directory=directory)
        self.stops, self.resumes = 0, 0
        self.enables = []

    def snapshot(self):return {'status':self.status}
    def busy(self):return self.alive
    def stop_lowcmd(self):self.stops += 1
    def tow3_control(self,enabled):self.enables.append(enabled)
    def resume_lowcmd(self,*args):raise AssertionError('must keep existing sender')


def request(bridge, action='motion', lease=None, *, automatic=True):
    lease=lease or uuid.uuid4().hex
    command=dict(id=uuid.uuid4().hex,action=action,lease=lease,token=bridge.token,at=bridge.clock(),
                 auto_resume=automatic,motion=payload('post_grasp_place' if automatic else 'return_home'))
    write_packet(bridge.directory/'lease.json',dict(lease=lease,at=bridge.clock()))
    write_packet(bridge.directory/'command.json',command)
    return command


def complete(bridge, *, at=None):
    bridge.session.status='WAIT_TOW3_ENABLE'
    write_packet(bridge.worker_directory/'record_motion_status.json',dict(
        id=bridge.request['id'],lease=bridge.lease,phase='completed',
        completed_at=bridge.clock() if at is None else at,at=bridge.clock()))


@pytest.mark.parametrize('mode',['LOW','WALK_LOW'])
@pytest.mark.parametrize('automatic',[False,True])
def test_one_sender_no_exit_or_reconnect_and_200ms_after_motion(tmp_path,mode,automatic):
    now=[100.]
    session=Session(tmp_path,mode);worker=session.active.process
    bridge=RecordHandoff(session,clock=lambda:now[0])
    command=request(bridge,automatic=automatic)
    bridge.poll({},tow_fresh=True)
    assert bridge.busy and bridge.phase=='moving' and session.enables==[False]
    assert read_packet(session.active.directory/'record_motion_request.json')['id']==command['id']
    for _ in range(3):bridge.poll({},tow_fresh=True)
    assert session.enables==[False]
    complete(bridge)
    now[0]=100.199;bridge.poll({},tow_fresh=True)
    assert bridge.busy is automatic
    now[0]=100.2;bridge.poll({},tow_fresh=True)
    assert not bridge.busy and bridge.reply['ok'] is True
    assert bridge.phase==('enabled' if automatic else 'wait_c')
    assert session.enables==([False,True] if automatic else [False])
    assert session.active.process is worker and session.alive
    assert session.stops==session.resumes==0
    bridge.poll({},tow_fresh=True)
    assert len(session.enables)==(2 if automatic else 1)


@pytest.mark.parametrize('failure',['heartbeat','abort','timeout','worker_fault','replaced','stale_tow_timeout','motion_error'])
def test_failed_or_cancelled_motion_never_enables(tmp_path,failure):
    now=[100.];session=Session(tmp_path);bridge=RecordHandoff(session,clock=lambda:now[0])
    command=request(bridge);bridge.poll({})
    if failure=='heartbeat':now[0]+=3
    elif failure=='abort':request(bridge,'abort',command['lease'])
    elif failure=='timeout':
        now[0]+=66;write_packet(bridge.directory/'lease.json',dict(lease=bridge.lease,at=now[0]))
    elif failure=='worker_fault':session.status='FAULT'
    elif failure=='replaced':session.active.directory=tmp_path/'other_worker'
    elif failure=='stale_tow_timeout':
        complete(bridge);bridge.poll({});now[0]+=31
        write_packet(bridge.directory/'lease.json',dict(lease=bridge.lease,at=now[0]))
    else:
        write_packet(bridge.worker_directory/'record_motion_status.json',dict(
            id=command['id'],lease=bridge.lease,phase='error',error='measured arrival failed'))
        session.status='FAULT'
    bridge.poll({})
    assert not bridge.busy and bridge.phase=='error' and bridge.reply['ok'] is False
    assert session.enables==[False]
    assert session.stops==(1 if failure=='abort' else 0)
    if failure not in ('abort','replaced'):
        cancellation=read_packet(bridge.worker_directory/'record_motion_cancel.json')
        assert cancellation['id']==command['id'] and cancellation['lease']==command['lease']
    if failure=='motion_error':
        assert 'measured arrival failed' in bridge.reply['error']


@pytest.mark.parametrize('failure',['expired','token','malformed','target','auto_rule','lease','busy'])
def test_bad_request_does_not_switch_sources(tmp_path,failure):
    session=Session(tmp_path);bridge=RecordHandoff(session)
    command=request(bridge)
    if failure=='expired':command['at']-=2
    elif failure=='token':command['token']='old-server'
    elif failure=='malformed':command['id']=[]
    elif failure=='target':command['motion']['segments'][0]['targets']['3']=1.
    elif failure=='auto_rule':command['auto_resume']=False
    elif failure=='lease':(bridge.directory/'lease.json').unlink()
    else:session.status='PLAYING_READY'
    write_packet(bridge.directory/'command.json',command)
    bridge.poll({})
    assert session.enables==[] and session.stops==0 and not bridge.busy
    assert not (session.active.directory/'record_motion_request.json').exists()


def test_late_abort_after_auto_ack_withdraws_owner(tmp_path):
    session=Session(tmp_path);bridge=RecordHandoff(session)
    command=request(bridge);bridge.poll({});complete(bridge,at=time.monotonic()-.3)
    bridge.poll({},tow_fresh=True)
    assert session.enables==[False,True]
    request(bridge,'abort',command['lease']);bridge.poll({})
    assert bridge.phase=='error' and session.stops==1


def test_console_blocks_c_during_motion_and_preserves_stop(tmp_path):
    session=Session(tmp_path);bridge=RecordHandoff(session)
    request(bridge);bridge.poll({})
    panel=SimpleNamespace(record_handoff=bridge,real_buttons=Mock())
    with pytest.raises(RuntimeError,match='인계 중'):
        ConsolePanel._request(panel,'tow3_right_c',{})
    ConsolePanel._request(panel,'stop_lowcmd',{})
    assert not bridge.busy and session.stops==1
    panel.real_buttons.set_active.assert_called_once_with(False)


def test_c_held_during_handoff_requires_release_and_new_press():
    buttons = RealTow3Buttons()
    stamp = time.monotonic_ns()
    def sample(pressed):
        nonlocal stamp
        stamp += 100_000_000
        values = [False]*8
        values[4] = pressed
        buttons.consume(SimpleNamespace(buttons=values, received_ns=stamp))
    buttons.set_active(True)
    sample(False); sample(False); sample(True); sample(True)
    assert buttons.events.get_nowait()[0] is True
    buttons.set_active(False)
    sample(True); sample(True)
    buttons.set_active(True)
    sample(True); sample(True)
    assert buttons.events.empty()
    sample(False); sample(False); sample(True); sample(True)
    assert buttons.events.get_nowait()[0] is True




@pytest.mark.parametrize('input_kind',['fresh','stale','future','missing'])
def test_panel_flushes_controls_preserves_input_and_next_c_pauses(tmp_path,input_kind):
    session=Session(tmp_path)
    session.heartbeat,session.tow3_input,session.action=Mock(),Mock(),Mock()
    bridge=RecordHandoff(session)
    request(bridge);bridge.poll({});complete(bridge,at=time.monotonic()-.3)
    panel=diagnostic_panel(session);panel.record_handoff=bridge
    stamp=time.monotonic_ns();source=[0.]*31
    panel.real_buttons.actions.put(('ready',stamp))
    panel.real_buttons.events.put((True,stamp))
    panel.requests.put(('tow3_enable','physical',stamp))
    if input_kind=='missing':source=None
    elif input_kind=='stale':stamp-=600_000_000
    elif input_kind=='future':stamp+=1_000_000_000
    panel.update(None,.05,source=source,received_ns=stamp)
    session.action.assert_not_called()
    session.tow3_input.assert_called_once_with(source,stamp,None)
    if input_kind!='fresh':
        assert session.enables==[False] and bridge.busy and not panel.real_buttons.active
        return
    assert session.enables==[False,True] and not bridge.busy
    assert panel.real_buttons.active and panel.real_buttons.enabled
    stamp-=400_000_000
    for pressed in (False,False,True):
        stamp+=100_000_000;buttons=[False]*8;buttons[4]=pressed
        panel.real_buttons.consume(SimpleNamespace(buttons=buttons,received_ns=stamp))
    panel.update(None,.06,source=source,received_ns=time.monotonic_ns())
    assert session.enables==[False,True,False] and not panel.real_buttons.enabled
