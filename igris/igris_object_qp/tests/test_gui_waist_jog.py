import asyncio
from types import SimpleNamespace
import time
import threading

import pytest

from igris_object_qp.gui_waist_jog import (
    GuiWaistJog, INTENT_FILE, LEASE_NS, LEFT_DIRECTION, RIGHT_DIRECTION,
    SOURCE_GUI, SOURCE_JOYSTICK, resolve_gui_waist_axes, scoped_button_row_css,
    read_and_resolve_gui_waist_axes, waist_jog_allowed,
)
from igris_object_qp.simulator_ipc import read_packet,write_packet


class Handle:
    def __init__(self,value=None):self.value=value;self.disabled=False


class Clock:
    def __init__(self,now=1_000_000_000):self.now=now
    def __call__(self):return self.now
    def advance(self,ns):self.now+=ns


def event(client_id):return SimpleNamespace(client_id=client_id)


def packet(source=SOURCE_GUI,direction=0,stamp=1_000_000_000):
    return dict(source=source,direction=direction,monotonic_ns=stamp)


def controller(tmp_path):
    clock=Clock();source=Handle(SOURCE_GUI);left=Handle();right=Handle()
    jog=GuiWaistJog(source,left,right,clock=clock)
    jog.bind(tmp_path,True);clock.advance(50_000_000)
    return jog,clock,source,left,right


def run(coro):return asyncio.run(coro)


def test_default_and_explicit_joystick_passthrough_leave_every_axis_unchanged():
    axes=[.3,.4,.5,.6,.7,.8]
    assert resolve_gui_waist_axes(axes,None,1)==axes
    assert resolve_gui_waist_axes(axes,packet(SOURCE_JOYSTICK,1,0),10**12)==axes


def test_robot_relative_direction_sign_and_only_yaw_substitution():
    # URDF waist_yaw axis is 0 0 -1: robot-left is negative joint yaw.
    assert LEFT_DIRECTION==-1. and RIGHT_DIRECTION==1.
    axes=[.25,.4,.5,.6,.7,.8]
    left=resolve_gui_waist_axes(axes,packet(direction=LEFT_DIRECTION),1_100_000_000)
    right=resolve_gui_waist_axes(axes,packet(direction=RIGHT_DIRECTION),1_100_000_000)
    assert left[0]==-1. and right[0]==1.
    assert left[1:]==right[1:]==axes[1:]


@pytest.mark.parametrize('gate',[
    dict(enabled=False,fresh=True,allow_waist=True),
    dict(enabled=True,fresh=False,allow_waist=True),
    dict(enabled=True,fresh=True,allow_waist=False),
])
def test_worker_enable_fresh_and_allow_waist_gates_force_zero(gate):
    axes=[.75,1,2,3,4,5]
    out=resolve_gui_waist_axes(axes,packet(direction=1),1_100_000_000,**gate)
    assert out[0]==0 and out[1:]==axes[1:]


def test_ttl_boundary_and_malformed_present_packet_fail_closed():
    axes=[.75,1,2,3,4,5];stamp=1_000_000_000
    assert resolve_gui_waist_axes(axes,packet(direction=-1,stamp=stamp),stamp+LEASE_NS)[0]==-1
    assert resolve_gui_waist_axes(axes,packet(direction=-1,stamp=stamp),stamp+LEASE_NS+1)[0]==0
    for bad in ({},[],packet(direction='left'),packet(direction=True),packet(stamp='old')):
        out=resolve_gui_waist_axes(axes,bad,stamp+1)
        assert out[0]==0 and out[1:]==axes[1:]


def test_absent_file_passes_through_but_present_invalid_json_fails_closed(tmp_path):
    axes=[.75,1,2,3,4,5]
    assert read_and_resolve_gui_waist_axes(tmp_path,axes,1)==axes
    (tmp_path/INTENT_FILE).write_text('{invalid')
    out=read_and_resolve_gui_waist_axes(tmp_path,axes,1)
    assert out[0]==0 and out[1:]==axes[1:]


def test_actual_hold_pulses_renew_release_and_timeout(tmp_path):
    jog,clock,_,left,_=controller(tmp_path)
    assert not left.disabled
    run(jog.hold(event(10),LEFT_DIRECTION))
    first=read_packet(tmp_path/INTENT_FILE)
    assert first['direction']==LEFT_DIRECTION
    clock.advance(150_000_000);run(jog.hold(event(10),LEFT_DIRECTION))
    renewed=read_packet(tmp_path/INTENT_FILE)
    assert renewed['monotonic_ns']==clock.now and renewed['direction']==LEFT_DIRECTION
    assert resolve_gui_waist_axes([0]*6,renewed,clock.now+LEASE_NS)[0]==LEFT_DIRECTION
    assert resolve_gui_waist_axes([0]*6,renewed,clock.now+LEASE_NS+1)[0]==0
    run(jog.release(event(10),LEFT_DIRECTION))
    assert read_packet(tmp_path/INTENT_FILE)['direction']==0


def test_opposite_clients_and_same_client_opposite_buttons_are_conservative_zero(tmp_path):
    jog,clock,_,_,_=controller(tmp_path)
    run(jog.hold(event(1),LEFT_DIRECTION))
    left_stamp=read_packet(tmp_path/INTENT_FILE)['monotonic_ns'];clock.advance(20_000_000)
    run(jog.hold(event(2),RIGHT_DIRECTION))
    assert read_packet(tmp_path/INTENT_FILE)['direction']==0
    clock.advance(20_000_000)
    run(jog.release(event(2),RIGHT_DIRECTION))
    remaining=read_packet(tmp_path/INTENT_FILE)
    assert remaining['direction']==LEFT_DIRECTION and remaining['monotonic_ns']==left_stamp
    run(jog.hold(event(1),RIGHT_DIRECTION))
    assert read_packet(tmp_path/INTENT_FILE)['direction']==0


def test_disconnect_clears_only_that_clients_hold(tmp_path):
    jog,clock,_,_,_=controller(tmp_path)
    run(jog.hold(event(1),LEFT_DIRECTION));clock.advance(20_000_000)
    run(jog.hold(event(2),LEFT_DIRECTION));held_stamp=read_packet(tmp_path/INTENT_FILE)['monotonic_ns']
    clock.advance(20_000_000)
    run(jog.on_client_disconnect(SimpleNamespace(client_id=1)))
    remaining=read_packet(tmp_path/INTENT_FILE)
    assert remaining['direction']==LEFT_DIRECTION and remaining['monotonic_ns']==held_stamp
    run(jog.on_client_disconnect(SimpleNamespace(client_id=2)))
    assert read_packet(tmp_path/INTENT_FILE)['direction']==0


def test_disabled_session_switch_and_mode_change_clear_without_resurrection(tmp_path):
    one=tmp_path/'one';two=tmp_path/'two';one.mkdir();two.mkdir()
    jog,clock,source,left,right=controller(one)
    run(jog.hold(event(4),RIGHT_DIRECTION))
    jog.bind(one,False)
    assert left.disabled and right.disabled
    assert read_packet(one/INTENT_FILE)['direction']==0
    jog.bind(two,True)
    assert read_packet(two/INTENT_FILE)['direction']==0
    # A queued pulse at the switch boundary is rejected; a later real pulse is accepted.
    run(jog.hold(event(4),RIGHT_DIRECTION))
    assert read_packet(two/INTENT_FILE)['direction']==0
    clock.advance(50_000_000);run(jog.hold(event(4),RIGHT_DIRECTION))
    assert read_packet(two/INTENT_FILE)['direction']==RIGHT_DIRECTION
    source.value=SOURCE_JOYSTICK;run(jog.on_source_update(event(4)))
    assert read_packet(two/INTENT_FILE)['source']==SOURCE_JOYSTICK
    assert read_packet(two/INTENT_FILE)['direction']==0 and left.disabled and right.disabled
    source.value=SOURCE_GUI;run(jog.on_source_update(event(4)))
    assert read_packet(two/INTENT_FILE)['direction']==0


def test_close_clears_intent_and_does_not_call_robot_api(tmp_path):
    jog,clock,_,left,right=controller(tmp_path)
    run(jog.hold(event(3),LEFT_DIRECTION));jog.close()
    assert read_packet(tmp_path/INTENT_FILE)['direction']==0
    assert left.disabled and right.disabled


@pytest.mark.parametrize(('status','expected'),[
    ('WAIT_TOW3_ENABLE',False),('TOW3_PAUSED',False),('TOW3_INPUT_HOLD',False),
    ('TOW3_RETURNING_READY',False),('TOW3_READY',False),('TOW3_READY_REJECTED',False),
    ('TOW3_FAULT',False),('FAULT',False),
    ('TOW3_TRACKING',True),('TOW3_BLENDING',True),('TOW3_ARM_HOLD',True),
])
def test_panel_status_gate(status,expected):
    session=SimpleNamespace(pending=None,active=SimpleNamespace(
        process=SimpleNamespace(is_alive=lambda:True)))
    assert waist_jog_allowed(session,status) is expected
    session.pending='ready'
    assert not waist_jog_allowed(session,status)


def test_scoped_css_mentions_only_owned_button_uuids():
    def button(uuid):return SimpleNamespace(_impl=SimpleNamespace(uuid=uuid))
    css=scoped_button_row_css(button('left-uuid'),button('right-uuid'))
    assert 'left-uuid' in css and 'right-uuid' in css
    assert 'button[id=' in css and 'width:50%' in css
    assert 'margin-inline:0!important' in css and 'box-sizing:border-box' in css
    assert css.count('{')==css.count('}')==3


def test_main_loop_bind_serializes_with_async_callback_write(monkeypatch,tmp_path):
    from igris_object_qp import gui_waist_jog
    one=tmp_path/'one';two=tmp_path/'two';one.mkdir();two.mkdir()
    jog,clock,_,_,_=controller(one)
    entered=threading.Event();unblock=threading.Event();bound=threading.Event();errors=[]
    original=gui_waist_jog.write_packet
    def blocked_write(path,value):
        entered.set()
        if not unblock.wait(1):raise TimeoutError('test writer was not released')
        original(path,value)
    monkeypatch.setattr(gui_waist_jog,'write_packet',blocked_write)
    def hold():
        try:run(jog.hold(event(7),LEFT_DIRECTION))
        except Exception as exc:errors.append(exc)
    def bind():
        try:jog.bind(two,True)
        except Exception as exc:errors.append(exc)
        finally:bound.set()
    hold_thread=threading.Thread(target=hold);hold_thread.start()
    assert entered.wait(1)
    bind_thread=threading.Thread(target=bind);bind_thread.start()
    assert not bound.wait(.05)  # bind cannot race the same-PID temporary writer.
    unblock.set();hold_thread.join(1);bind_thread.join(1)
    assert not hold_thread.is_alive() and not bind_thread.is_alive()
    assert bound.is_set() and not errors
    assert read_packet(one/INTENT_FILE)['direction']==0  # Session switch clears the old lease.
    assert read_packet(two/INTENT_FILE)['direction']==0


def test_ready_worker_substitutes_only_yaw_before_existing_bridge(monkeypatch,tmp_path):
    from igris_object_qp.hoist_session import _ready_tow3_trial
    from igris_object_qp import integrated_handover,ready_gains,tow3_continuous
    captured={}
    class Bridge:
        def __init__(self,held,*args,**kwargs):
            self.q=list(held);self.enabled=False;self.input_event=None
        def enable(self):self.enabled=True
        def pause(self):self.enabled=False
        def action(self,action):pass
        def step(self,source,**kwargs):
            captured.update(source=list(source),kwargs=kwargs)
            return self.q,'TRACKING'
    monkeypatch.setattr(integrated_handover,'IntegratedHandover',Bridge)
    monkeypatch.setattr(ready_gains,'restore_tracking_gains',lambda *args:True)
    monkeypatch.setattr(tow3_continuous,'send_handover_target',lambda *args,**kwargs:False)
    stamp=time.monotonic_ns();source=[float(i)/100 for i in range(31)]
    write_packet(tmp_path/'tow3_input.json',dict(
        q=source,received_ns=stamp,axes=[.75,.1,.2,.6,.4,.5]))
    write_packet(tmp_path/INTENT_FILE,packet(direction=LEFT_DIRECTION,stamp=stamp))
    motion=SimpleNamespace(_current_q=[0.]*31)
    def report(status,*args):
        if status=='WAIT_TOW3_ENABLE':
            write_packet(tmp_path/'tow3_control.json',dict(enabled=True))
    result=_ready_tow3_trial(motion,[([0.]*14,.02)],tmp_path,
        lambda:False,report,qp=object(),skip_ready=True)
    assert result=='CANCELLED'
    assert captured['kwargs']['waist_axis']==LEFT_DIRECTION
    assert captured['kwargs']['width_axis']==.6
    assert captured['source']==source  # arms and waist roll/pitch stay on the existing path.
