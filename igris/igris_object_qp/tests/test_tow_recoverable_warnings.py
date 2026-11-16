"""Recovery keeps the same fake Core owner; no DDS or hardware is opened."""
import time

import numpy as np
import pytest

from igris_object_qp.hoist_session import ready_tow3_trial, heartbeat_fresh
from igris_object_qp.record_motion import RecordMotionWarning
from igris_object_qp.simulator_ipc import read_packet, write_packet
from test_record_motion import context, motion_context, command
from test_walk_low_authority import backend
from test_hoist_session import fixture_backend


@pytest.mark.parametrize('mode', ['LOW', 'WALK_LOW'])
def test_repeated_boundary_holds_safe_target_and_can_retreat(mode):
    b=backend() if mode=='WALK_LOW' else fixture_backend()
    b.current['other_writer']=False
    with context(b,mode) as robot:
        with motion_context(robot,mode) as motion:
            motion._tracking_error_gate=False
            initial_events=list(b.events)
            first=motion.servo({'left_shoulder_pitch':4.},duration=4.)
            assert first['boundary_projected']
            safe=list(first['applied_target_q'])
            for _ in range(5):
                reply=motion.servo({'left_shoulder_pitch':4.},duration=.01,interpolation='linear')
                assert reply['boundary_projected']
                np.testing.assert_allclose(reply['applied_target_q'],safe,atol=1e-8)
            assert b.events==initial_events and not motion._truncated
            reply=motion.servo({'left_shoulder_pitch':safe[15]-.001},duration=.01,interpolation='linear')
            assert not reply['boundary_projected']
            assert motion._current_q[15] < safe[15]


def test_invalid_projection_origin_is_still_fatal():
    b=backend()
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            motion._current_q[15]=4.
            before=len(b.published)
            with pytest.raises(ValueError,match='invalid current target'):
                motion.servo({'left_shoulder_pitch':5.},duration=.01,interpolation='linear')
            assert len(b.published)==before


def test_generic_core_session_keeps_existing_no_progress_guard():
    from igris_core import Robot
    b=backend()
    with Robot(backend=b,boundary_policy='project',walk_low_minimum_motion_duration_s=.01) as robot:
        robot.prepare(mode='walk_low')
        with robot.motion(tracking_error_gate=False) as motion:
            motion.servo({'left_shoulder_pitch':4.},duration=4.)
            before=len(b.published)
            with pytest.raises(ValueError,match='no recoverable safe prefix'):
                motion.servo({'left_shoulder_pitch':4.},duration=.01,interpolation='linear')
            assert len(b.published)==before


def test_gui_heartbeat_gap_holds_then_recovers_without_releasing_owner(tmp_path):
    b=backend();reports=[];frames=[]
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            began=b.clock();initial_events=list(b.events)
            source=list(motion._current_q);source[17]=.2
            def feed():
                write_packet(tmp_path/'tow3_input.json',dict(q=source,received_ns=time.monotonic_ns()))
            original_publish=b.publish
            def publish(frame):
                original_publish(frame);feed()
                frames.append((b.clock()-began,list(frame['q'])))
            b.publish=publish
            def report(status,error=''):
                reports.append((status,error))
                if status=='WAIT_TOW3_ENABLE':
                    write_packet(tmp_path/'tow3_control.json',dict(enabled=True));feed()
            result=ready_tow3_trial(motion,[(source[15:29],0.)],tmp_path,
                lambda:b.clock()-began>=1.5,report,clock=b.clock,skip_ready=True,continuous_tow3=True,
                heartbeat_ok=lambda:not .35<=b.clock()-began<.85)
            assert result=='CANCELLED' and b.clock()-began>=1.5
            assert b.events==initial_events
            held=np.asarray([q for t,q in frames if .40<t<.82])
            assert len(held)>10
            np.testing.assert_allclose(held,np.tile(held[0],(len(held),1)))
            assert frames[-1][1][17]>held[-1,17]
            assert any(status=='TOW3_INPUT_HOLD' and 'heartbeat' in error for status,error in reports)


@pytest.mark.parametrize('failure', ['lease', 'gui', 'handoff_cancel', 'recording_age', 'preflight_goal'])
def test_record_warning_returns_to_hold_with_same_owner(tmp_path,failure):
    b=backend();b.current['other_writer']=False
    reports=[];failed=[False];recovered=[None];held=[]
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            cmd,heartbeat=command(tmp_path,b,'init_pose')
            cmd['motion']['segments'][0]['targets']['17']=.2
            if failure=='preflight_goal':
                cmd['motion']['segments'][0]['targets']['17']=100.
                failed[0]=True
            first=len(b.published);initial_events=list(b.events)
            original_publish=b.publish
            def publish(frame):
                original_publish(frame)
                b.current['joint_q']=list(frame['q']);b.current['motor_q']=list(frame['q'])
                heartbeat()
                if len(b.published)-first==60:
                    failed[0]=True
                    if failure=='lease':write_packet(tmp_path/'lease.json',dict(lease='lost',at=b.clock()))
                    if failure=='handoff_cancel':write_packet(tmp_path/'record_motion_cancel.json',dict(
                        id=cmd['id'],lease=cmd['lease'],reason='handoff timeout'))
                    if failure=='recording_age':b.current['ages_s']=dict(lowstate=.2,robotstate=0.,status=0.)
                if recovered[0] is not None:held.append(list(frame['q']))
            b.publish=publish
            def report(status,error=''):
                reports.append((status,error))
                if status=='WAIT_TOW3_ENABLE':
                    if not (tmp_path/'record_motion_request.json').exists():
                        write_packet(tmp_path/'record_motion_request.json',cmd)
                    elif recovered[0] is None:
                        recovered[0]=b.clock()
            result=ready_tow3_trial(motion,[(motion._current_q[15:29],0.)],tmp_path,
                lambda:recovered[0] is not None and b.clock()-recovered[0]>=.3,
                report,clock=b.clock,skip_ready=True,continuous_tow3=True,
                heartbeat_ok=lambda:failure!='gui' or not failed[0])
            assert result=='CANCELLED' and failed[0] and recovered[0] is not None
            assert b.events==initial_events and len(held)>=10
            np.testing.assert_allclose(held,np.tile(held[0],(len(held),1)))
            assert read_packet(tmp_path/'record_motion_status.json')['phase']=='error'
            assert read_packet(tmp_path/'tow3_control.json')['enabled'] is False
            assert any(error for status,error in reports if status=='WAIT_TOW3_ENABLE')


@pytest.mark.parametrize('fault', ['mode', 'writer', 'publish'])
def test_record_hardware_fault_still_escapes_worker_recovery(tmp_path,fault):
    b=backend();b.current['other_writer']=False
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            cmd,heartbeat=command(tmp_path,b,'init_pose')
            first=len(b.published);original_publish=b.publish
            def publish(frame):
                original_publish(frame);heartbeat()
                if len(b.published)-first==60:
                    if fault=='mode':b.current['mode']='STOP'
                    elif fault=='writer':b.current['other_writer']=True
                    else:raise OSError('synthetic publisher failure')
            b.publish=publish
            def report(status,error=''):
                if status=='WAIT_TOW3_ENABLE':write_packet(tmp_path/'record_motion_request.json',cmd)
            with pytest.raises((RuntimeError,OSError)) as caught:
                ready_tow3_trial(motion,[(motion._current_q[15:29],0.)],tmp_path,
                    lambda:False,report,clock=b.clock,skip_ready=True,continuous_tow3=True)
            assert not isinstance(caught.value,RecordMotionWarning)


@pytest.mark.parametrize('packet', [None, {}, {'at':'bad'}, {'at':float('nan')}, {'at':-1.}])
def test_missing_or_invalid_gui_heartbeat_is_not_fresh(tmp_path,packet):
    import json
    if packet is not None:(tmp_path/'heartbeat.json').write_text(json.dumps(packet))
    assert not heartbeat_fresh(tmp_path)


def test_walk_worker_keeps_stop_separate_from_gui_heartbeat(tmp_path,monkeypatch):
    from igris_object_qp import walk_low_session, walk_low_authority, hoist_session
    b=backend();write_packet(tmp_path/'heartbeat.json',dict(at=time.monotonic()))
    real_class=walk_low_authority.PolicyOwnedWalkRobot
    monkeypatch.setattr(walk_low_authority,'PolicyOwnedWalkRobot',
        lambda **kwargs:real_class(backend=b,walk_low_minimum_motion_duration_s=.01))
    def trial(motion,plan,directory,stopped,report,**kwargs):
        (tmp_path/'heartbeat.json').unlink()
        assert not stopped() and not kwargs['heartbeat_ok']()
        (tmp_path/'stop').touch()
        assert stopped()
        return 'CANCELLED'
    monkeypatch.setattr(hoist_session,'ready_tow3_trial',trial)
    walk_low_session._worker(tmp_path,'unused','unused',dict(samples=[dict(q31=[0.]*31)]),False)
    assert read_packet(tmp_path/'status.json')['status']=='OVERLAY_STOPPED_NO_MODE_COMMAND'


@pytest.mark.parametrize('status', ['WAIT_TOW3_ENABLE', 'TOW3_PAUSED'])
def test_physical_c_resumes_once_after_worker_cancels_gain_transition(tmp_path,status):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from test_record_handoff import Session
    from test_console_panel import diagnostic_panel
    session=Session(tmp_path);session.status=status
    session.heartbeat,session.tow3_input,session.action=Mock(),Mock(),Mock()
    control=session.active.directory/'tow3_control.json'
    def enable(value):
        session.enables.append(value);write_packet(control,dict(enabled=value))
    session.tow3_control=enable
    panel=diagnostic_panel(session)
    panel.real_buttons.set_active(True);panel.real_buttons.set_enabled(True)
    write_packet(control,dict(enabled=False))
    panel.update(None,.05)
    assert not panel.real_buttons.enabled
    stamp=time.monotonic_ns()-500_000_000
    for pressed in (False,False,True,True):
        stamp+=100_000_000;buttons=[False]*8;buttons[4]=pressed
        panel.real_buttons.consume(SimpleNamespace(buttons=buttons,received_ns=stamp))
    panel.update(None,.06)
    assert session.enables==[True]
    assert panel.real_buttons.enabled  # WAIT status may lag the accepted enable request.
