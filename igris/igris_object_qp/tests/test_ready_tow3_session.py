import time
import numpy as np
import pytest
from igris_object_qp.hoist_session import ready_tow3_trial
from igris_object_qp.simulator_ipc import write_packet


@pytest.mark.parametrize('action, entry_seconds', [
    ('post_grasp_place', 1.8), ('pre_pick', 1.2), ('return_home', 1.2), ('init_pose', 1.2)])
def test_only_placement_rotation_selects_slow_record_handover(monkeypatch, tmp_path, action, entry_seconds):
    from types import SimpleNamespace
    from igris_object_qp import record_motion, tow3_live
    bridges = []
    class Bridge(tow3_live.Tow3LiveHandover):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            bridges.append(self)
    monkeypatch.setattr(tow3_live, 'Tow3LiveHandover', Bridge)
    monkeypatch.setattr(record_motion, 'execute_record_motion', lambda *a, **kw: None)
    monkeypatch.delenv('IGRIS_TEST_TOW_OFFSET', raising=False)
    def report(status):
        if status == 'WAIT_TOW3_ENABLE':
            write_packet(tmp_path/'record_motion_request.json', dict(id=1, motion=dict(action=action)))
    result = ready_tow3_trial(SimpleNamespace(_current_q=[0.]*31), [([0.]*14, .02)], tmp_path,
        lambda: len(bridges) == 2, report, skip_ready=True, continuous_tow3=True)
    assert result == 'CANCELLED'
    assert not bridges[0].record_handover_pending
    assert bridges[0].record_entry_seconds == 1.2
    assert bridges[1].record_handover_pending
    assert bridges[1].record_entry_seconds == entry_seconds


def test_worker_receives_shoulder_toggle_and_defaults_to_on(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from igris_object_qp import tow3_continuous, tow3_live
    captured = []
    class Bridge:
        def __init__(self, *args, **kwargs):
            self.enabled = False;self.input_event = None;self.waist_alignment_pending = None
        def step(self, source, **kwargs):
            captured.append(kwargs['shoulder_interpolation_enabled'])
            return [0.]*31, 'PAUSED'
    monkeypatch.setattr(tow3_continuous, 'Tow3ContinuousHandover', Bridge)
    monkeypatch.setattr(tow3_live, 'Tow3LiveHandover', Bridge)
    monkeypatch.setattr(tow3_continuous, 'append_waist_velocity_event', lambda *a, **kw: None)
    monkeypatch.setattr(tow3_continuous, 'send_handover_target', lambda *a, **kw: False)
    for setting in ({}, {'shoulder_interpolation_enabled': False},
                    {'shoulder_interpolation_enabled': True}, {'shoulder_interpolation_enabled': 'false'}):
        write_packet(tmp_path/'tow3_input.json', dict(q=[0.]*31, received_ns=0, **setting))
        ready_tow3_trial(SimpleNamespace(_current_q=[0.]*31), [([0.]*14,.02)], tmp_path,
                         lambda: False, lambda *a: None, skip_ready=True, continuous_tow3=True)
    assert captured == [True, False, True, True]


def test_skip_ready_preserves_endpoint_separate_from_hold_origin(tmp_path,monkeypatch):
    from igris_object_qp.integrated_handover import IntegratedHandover
    captured={}
    original=IntegratedHandover.__init__
    def capture(self,held,qp,ready,**kwargs):
        captured['held']=list(held);captured['ready']=list(ready)
        original(self,held,qp,ready,**kwargs)
    monkeypatch.setattr(IntegratedHandover,'__init__',capture)
    class Motion:
        _current_q=[0.]*31
    target=[0.]*14;target[0]=.3
    ready_tow3_trial(Motion(),[(target,0.)],tmp_path,lambda:True,lambda _:None,
                     skip_ready=True,qp=object(),held_q=[.01]*31)
    np.testing.assert_array_equal(captured['held'],Motion._current_q)
    assert captured['ready'][15]==.3


def test_ready_wait_handover_pause_and_stop(tmp_path):
    commands=[];reports=[];now=[0.];phase=[0]
    plan=[([0.]*14,.02)]
    class Motion:
        def servo(self,q,duration):
            commands.append(q.copy());now[0]+=duration
            assert 'waist_yaw' not in q and len(q)==14
    def report(s):reports.append(s)
    def stopped():
        if len(commands)==4 and phase[0]==0:
            assert all(all(v==0 for v in c.values()) for c in commands)
            q=[0.]*31;q[15]=.2
            write_packet(tmp_path/'tow3_input.json',dict(q=q,received_ns=time.monotonic_ns()))
            write_packet(tmp_path/'tow3_control.json',dict(enabled=True));phase[0]=1
        if len(commands)==35:
            write_packet(tmp_path/'tow3_control.json',dict(enabled=False))
        return len(commands)>=45
    result=ready_tow3_trial(Motion(),plan,tmp_path,stopped,report,clock=lambda:now[0])
    assert result=='CANCELLED' and 'WAIT_TOW3_ENABLE' in reports
    assert commands[4]==commands[3]  # first handover target is held pose
    assert commands[34]!=commands[4]
    assert commands[-1]==commands[35]


def test_no_enable_holds_until_external_stop(tmp_path):
    now=[0.];commands=[]
    class Motion:
        def servo(self,q,duration):commands.append(q);now[0]+=10
    def stopped():
        return len(commands) >= 5
    result=ready_tow3_trial(Motion(),[([0.]*14,.02)],tmp_path,stopped,lambda _:None,clock=lambda:now[0])
    assert result=='CANCELLED'
    assert len(commands) == 5
    assert all(all(v==0 for v in q.values()) for q in commands)


def test_walk_low_handover_never_emits_a_waist_target(tmp_path):
    commands=[]
    class Motion:
        _current_q=[0.]*31
        def servo(self,q,duration):commands.append(q.copy())
    q=[0.]*31
    write_packet(tmp_path/'tow3_input.json',dict(q=q,received_ns=time.monotonic_ns(),axes=[1.,0.,0.,1.,0.,0.]))
    write_packet(tmp_path/'tow3_control.json',dict(enabled=True))
    result=ready_tow3_trial(Motion(),[([0.]*14,.02)],tmp_path,
        lambda:len(commands)>=3,lambda _:None,skip_ready=True,qp=object(),
        allow_waist=False)
    # The minimal QP stub cannot be entered, but every emitted arm command is
    # still scoped before that rejected object-mode path is reached.
    assert result=='CANCELLED'
    assert commands and all('waist_yaw' not in command for command in commands)


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
def test_enable_keeps_contact_command_through_gain_restore_and_tow_blend(tmp_path, mode):
    import json
    from pathlib import Path
    from igris_core import Robot
    from igris_object_qp.hoist_hold import hoist_motion
    from igris_object_qp.ready_gains import enter_ready_gains
    from test_hoist_session import fixture_backend
    from test_walk_low_authority import backend, PolicyOwnedWalkRobot
    b=backend() if mode=='WALK_LOW' else fixture_backend()
    b.stop_publishing=lambda:None
    cls=PolicyOwnedWalkRobot if mode=='WALK_LOW' else Robot
    profile=Path(__file__).parents[1]/'config'/(
        'ig17.walk_low_object_qp.toml' if mode=='WALK_LOW' else 'ig17.hoist_object_qp.toml')
    with cls(config=profile,backend=b,minimum_motion_duration_s=.01,
             walk_low_minimum_motion_duration_s=.01) as robot:
        if mode=='WALK_LOW':robot.prepare()
        else:robot.attach_low()
        context=(robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch'],
                              tracking_error_gate=False,sender_gap_gate=False)
                 if mode=='WALK_LOW' else hoist_motion(robot))
        with context as motion:
            motion.servo({'left_shoulder_yaw':-.64},duration=3.)
            enter_ready_gains(motion,lambda:False)
            first=len(b.published);began=b.now
            def report(status, *args):
                if status=='WAIT_TOW3_ENABLE':
                    # Box contact leaves the robot short of the previous squeeze target.
                    b.current['motor_q'][17]=b.current['joint_q'][17]=-.4
                    target=list(motion._current_q);target[17]=-.2
                    write_packet(tmp_path/'tow3_input.json',dict(q=target,received_ns=time.monotonic_ns()))
                    write_packet(tmp_path/'tow3_control.json',dict(enabled=True))
            result=ready_tow3_trial(motion,[(motion._current_q[15:29],0.)],tmp_path,
                lambda:b.now-began>=3.5,report,clock=b.clock,skip_ready=True,
                continuous_tow3=True)
            assert result=='CANCELLED'
            commands=b.published[first:]
            assert commands[0]['q'][17] == -.64
            assert all(-.640000001 <= c['q'][17] <= -.199999999 for c in commands)
            # The gain ramp holds the squeeze command despite the contact-state gap.
            ramp=[c for c in commands if c['kp'][17]<150.]
            assert ramp and all(c['q'][17]==-.64 for c in ramp)
            assert commands[-1]['q'][17] == pytest.approx(-.2,abs=1e-5)
            assert motion._ready_gain_state['active'] is False
            rows=[json.loads(row) for row in (tmp_path/'tow3_enable_origin.jsonl').read_text().splitlines()]
            assert len(rows)==1  # Normal tracking must not rebase every packet.
            assert rows[0]['source']=='last_applied_command'
            assert rows[0]['previous_command_q'][17]==-.64
            assert rows[0]['measured_motor_q'][17]==-.4
            assert rows[0]['applied_q'][17]==-.64
            assert rows[0]['tow3_source_q'][17]==-.2
            assert rows[0]['entry_target_q'] is None and rows[0]['live_target_entry']
            assert any(t['interpolation']=='linear' for t in motion.trace)


@pytest.mark.parametrize('failure', ['stale','nonfinite','cancel'])
def test_invalid_enable_origin_never_publishes_or_starts_blend(tmp_path, failure):
    from test_walk_low_authority import backend, PolicyOwnedWalkRobot
    b=backend();enable_stops=[0]
    with PolicyOwnedWalkRobot(backend=b,walk_low_minimum_motion_duration_s=.01) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            def report(status,*args):
                if status=='WAIT_TOW3_ENABLE':
                    write_packet(tmp_path/'tow3_control.json',dict(enabled=True))
                    if failure=='stale':b.current['fresh']=False
                    if failure=='nonfinite':b.current['motor_q'][17]=float('nan')
            def stopped():
                enable_stops[0]+=1
                return failure=='cancel' and enable_stops[0]>=2
            def run():
                return ready_tow3_trial(motion,[([0.]*14,0.)],tmp_path,stopped,report,
                                        clock=b.clock,skip_ready=True,continuous_tow3=True)
            if failure=='cancel':assert run()=='CANCELLED'
            else:
                with pytest.raises(RuntimeError):run()
            assert not b.published
            assert not (tmp_path/'tow3_enable_origin.jsonl').exists()


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
def test_post_grasp_handoff_keeps_action_and_uses_live_tow_after_gain_restore(tmp_path, mode):
    import json
    import numpy as np
    from test_record_motion import context, motion_context, command, POSES
    from test_walk_low_authority import backend
    from test_hoist_session import fixture_backend
    from igris_object_qp.tow3_live import RECORD_ENTRY_PEAK_VELOCITY
    b=backend() if mode=='WALK_LOW' else fixture_backend()
    b.stop_publishing=lambda:None
    b.current['other_writer']=False
    q=[0.]*31;q[15:29]=POSES['home_positions'];q[0]=.844
    b.current['joint_q']=q.copy();b.current['motor_q']=q.copy()
    cmd,heartbeat=command(tmp_path,b)
    complete_at=[None];auto_at=[None];switch_index=[None];target=[None]
    command_times=[]
    original_publish=b.publish
    def publish(frame):
        original_publish(frame)
        command_times.append(b.clock())
        b.current['joint_q']=list(frame['q']);b.current['motor_q']=list(frame['q'])
        if complete_at[0] is None:
            b.current['joint_q'][17]=b.current['motor_q'][17]=max(frame['q'][17],-.4)
        heartbeat()
        if target[0] is not None:
            # TOW reverses during gain restore, after the enable-time sample.
            if auto_at[0] is not None and b.clock()-auto_at[0]>=.1:
                target[0][17]=-.8
            write_packet(tmp_path/'tow3_input.json',dict(q=target[0],received_ns=time.monotonic_ns(),
                shoulder_interpolation_enabled=False))
    b.publish=publish
    with context(b,mode) as robot:
        with motion_context(robot,mode) as motion:
            cmd['at']=b.clock();heartbeat();initial_events=b.events.copy()
            def report(status,*args):
                if status=='WAIT_TOW3_ENABLE':
                    if not (tmp_path/'record_motion_request.json').exists():
                        write_packet(tmp_path/'record_motion_request.json',cmd)
                    elif complete_at[0] is None:
                        complete_at[0]=b.clock()
                        target[0]=list(motion._current_q);target[0][17]=-.2
            def stopped():
                if complete_at[0] is not None and auto_at[0] is None and b.clock()-complete_at[0]>=.2:
                    auto_at[0]=b.clock();switch_index[0]=len(b.published)
                    # The old squeeze target differs from the latest measured contact pose.
                    b.current['joint_q'][17]=b.current['motor_q'][17]=-.4
                    write_packet(tmp_path/'tow3_control.json',dict(enabled=True))
                    write_packet(tmp_path/'actions.json',dict(events=[dict(
                        id=1,action='tow3_reconnect',stamp=time.monotonic_ns())]))
                return auto_at[0] is not None and b.clock()-auto_at[0]>=5.
            result=ready_tow3_trial(motion,[(q[15:29],0.)],tmp_path,stopped,report,
                                    clock=b.clock,skip_ready=True,continuous_tow3=True)
            assert result=='CANCELLED' and b.events==initial_events
            commands=np.asarray([c['q'] for c in b.published[switch_index[0]:]])
            elapsed=np.asarray(command_times[switch_index[0]:])-auto_at[0]
            origin=POSES['post_grasp_positions'][2]
            assert commands[0,17]==origin
            assert np.all(commands[elapsed<.49,17]==origin)
            assert np.all(commands[:,17]<=origin+1e-9)  # Never travel toward the stale -.2 target.
            first_tracking=commands[(elapsed>=.50)&(elapsed<.56),17]
            assert len(first_tracking)>0 and first_tracking[-1]<origin-1e-6
            assert np.max(np.abs(np.diff(commands[:,17])))<=RECORD_ENTRY_PEAK_VELOCITY*.01+1e-9
            aligned_index = np.flatnonzero(np.abs(commands[:,17]+.8) < 1e-8)[0]
            assert 1.45 <= elapsed[aligned_index] <= 1.60  # Gain restore plus the 1.02 s entry.
            assert np.max(np.abs(np.diff(commands[aligned_index:,17]))) <= .6*.01+1e-9
            assert commands[:,17].min()>=-.8-1e-9
            assert commands[-1,17]==pytest.approx(-.8,abs=1e-5)
            assert np.all(commands[:,0]==pytest.approx(-1.266))
            assert .2<=auto_at[0]-complete_at[0]<.23
            rows=[json.loads(row) for row in (tmp_path/'tow3_enable_origin.jsonl').read_text().splitlines()]
            assert len(rows)==1
            assert rows[0]['previous_command_q'][17]==POSES['post_grasp_positions'][2]
            assert rows[0]['applied_q'][17]==origin
            assert rows[0]['measured_motor_q'][17]==-.4
            assert rows[0]['tow3_source_q'][17]==-.2
            assert rows[0]['entry_target_q'] is None and rows[0]['live_target_entry']
