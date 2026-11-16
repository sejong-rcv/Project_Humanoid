"""No DDS, sockets, simulator or robot process is created by these tests."""
from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest

from igris_object_qp.simulator_ipc import write_packet
from igris_object_qp.walk_step_session import (
    run_step_loop, walking_readiness, walking_permission, heartbeat_readiness, WalkStepSession,
)
from igris_object_qp.walk_step_transport import walk_message, WalkDdsTransport


class Clock:
    def __init__(self):self.now=10.
    def __call__(self):return self.now
    def sleep(self,dt):self.now=round(self.now+dt,8)


@dataclass
class Config:
    max_sample_age_s:float=.3


class Controller:
    def __init__(self):
        self.config=Config();self.state='DISABLED';self.enabled=False
        self.command=(0.,0.,0.);self.requests=[];self.reason='';self.completed=0
    def enable(self,now):self.enabled=True;self.state='IDLE'
    def request(self,direction,now):
        self.requests.append(direction);self.state='SWING';return True
    def update(self,sample,now,permitted=True,input_available=True,unavailable_reason=None):
        if not permitted:self.stop('not permitted',now)
        if not input_available:self.suspend(unavailable_reason,now)
        if self.enabled and self.state=='SWING':
            if now<10.6:self.command=(.25,0.,0.)
            else:self.command=(0.,0.,0.);self.state='ZERO';self.completed=1
        return self.command
    def suspend(self,reason,now):
        self.state='WAIT_INPUT';self.enabled=True;self.command=(0.,0.,0.);self.reason=reason
    def fault(self,reason,now):
        self.state='FAULT';self.enabled=False;self.command=(0.,0.,0.);self.reason=reason
    def stop(self,reason,now):
        self.state='DISABLED';self.enabled=False;self.command=(0.,0.,0.);self.reason=reason
    def snapshot(self):return dict(state=self.state,enabled=self.enabled,command=list(self.command),
                                   reason=self.reason,completed=self.completed)


def directory(tmp_path):
    tmp_path.mkdir(parents=True,exist_ok=True)
    (tmp_path/'requests').mkdir();(tmp_path/'processed').mkdir()
    return tmp_path


def monitor_packet(**changes):
    robot=dict(mode='WALK_LOW',real=True,torque_on=True,estop=False,
               ages_s=dict(robotstate=.01,status=.01))
    for key,value in changes.items():
        if key=='ipc_age_s':continue
        if key in robot:robot[key]=value
        elif key in robot['ages_s']:robot['ages_s'][key]=value
    return dict(kind='READ_ONLY',ipc_age_s=changes.get('ipc_age_s',.01),robot=robot)


def test_walking_readiness_distinguishes_transient_from_fresh_revoke():
    allowed=walking_readiness(monitor_packet())
    assert allowed['allowed'] and walking_permission(monitor_packet())
    for change in (dict(ipc_age_s=.6),dict(robotstate=2.1),dict(status=2.1)):
        decision=walking_readiness(monitor_packet(**change))
        assert not decision['allowed'] and decision['transient']
        assert any(word in decision['reason'] for word in ('IPC','RobotState','status'))
    for change in (dict(mode='LOW'),dict(real=False),dict(torque_on=False),dict(estop=True)):
        decision=walking_readiness(monitor_packet(**change))
        assert not decision['allowed'] and not decision['transient']


@pytest.mark.parametrize('changes,word',[
    ({'robotstate':3.,'estop':True},'E-stop'),
    ({'robotstate':3.,'torque_on':False},'Torque'),
    ({'status':3.,'mode':'LOW'},'mode'),
    ({'robotstate':3.,'estop':True,'torque_on':None},'E-stop'),
])
def test_fresh_revocation_dominates_unrelated_stale_or_missing_source(changes,word):
    decision=walking_readiness(monitor_packet(**changes))
    assert not decision['allowed'] and not decision['transient']
    assert word in decision['reason']
    # IPC freshness is required to trust any embedded source.
    cached=walking_readiness(monitor_packet(**changes,ipc_age_s=.6))
    assert cached['transient'] and not cached['allowed']


def test_stale_bad_flags_and_aggregate_real_do_not_falsely_revoke():
    for changes in ({'status':3.,'estop':True}, {'robotstate':3.,'mode':'LOW'},
                    {'status':3.,'real':False}, {'robotstate':3.,'real':False}):
        decision=walking_readiness(monitor_packet(**changes))
        assert not decision['allowed'] and decision['transient']


@pytest.mark.parametrize('key,value,word',[
    ('ipc_age_s',.49,'IPC'),('status',1.99,'status'),('robotstate',1.99,'RobotState'),
])
def test_heartbeat_age_advances_enclosed_telemetry_ages(key,value,word):
    captured=walking_readiness(monitor_packet(**{key:value}))
    heartbeat=dict(captured_at=10.,readiness=captured)
    assert heartbeat_readiness(heartbeat,10.)['allowed']
    current=heartbeat_readiness(heartbeat,10.2)
    assert not current['allowed'] and current['transient']
    assert word in current['reason'] and current['heartbeat_age_s']==pytest.approx(.2)
    age_key={'status':'status_age_s','robotstate':'robotstate_age_s'}.get(key,key)
    assert current[age_key]==pytest.approx(value+.2)
    assert captured[age_key]==value  # Leave captured evidence unchanged.
    stale_bad=walking_readiness(monitor_packet(status=3.,torque_on=False,estop=True))
    assert stale_bad['transient'] and 'status' in stale_bad['reason']


def test_session_heartbeat_contains_capture_and_detailed_decision(tmp_path,monkeypatch):
    from igris_object_qp.simulator_ipc import read_packet
    path=directory(tmp_path);session=WalkStepSession('profile','xml',tmp_path/'logs')
    session.directory=path
    monkeypatch.setattr('igris_object_qp.walk_step_session.time.monotonic',lambda:12.25)
    session.heartbeat(monitor_packet())
    heartbeat=read_packet(path/'heartbeat.json')
    assert heartbeat['at']==heartbeat['captured_at']==12.25
    assert heartbeat['permitted'] and heartbeat['readiness']['allowed']
    assert heartbeat['readiness']['status_age_s']==.01


class Transport:
    def __init__(self,path,clock,*,stop_at=10.9,lease_until=100.,bad_fk=False):
        self.path=path;self.clock=clock;self.commands=[];self.stop_at=stop_at
        self.lease_until=lease_until;self.bad_fk=bad_fk
    def read(self,now):
        if now<self.lease_until:write_packet(self.path/'heartbeat.json',dict(at=now,permitted=True))
        if now>=self.stop_at and not (self.path/'stop.json').exists():
            write_packet(self.path/'stop.json',dict(reason='test_stop'))
        if now==10.2:
            write_packet(self.path/'requests'/'00001.json',dict(at=now,direction='forward'))
        return (dict(at=now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.]),
                dict(at=now,walk_low=True,real=True))
    def write(self,command):self.commands.append((self.clock(),tuple(command)))


def test_loop_repeated_velocity_through_swing_zero_flush_and_log(tmp_path):
    path=directory(tmp_path);clock=Clock();c=Controller();t=Transport(path,clock)
    fk=SimpleNamespace(sample=lambda q,imu,at:SimpleNamespace(at=at))
    run_step_loop(path,c,fk,t,clock=clock,sleep=clock.sleep)
    moving=[at for at,cmd in t.commands if cmd!=(0.,0.,0.)]
    assert len(moving)>3 and min(moving)==10.2 and max(moving)==10.55
    assert all(cmd==(0.,0.,0.) for at,cmd in t.commands if at>=10.6)
    assert t.commands[-1][0]>=11.9
    assert all(b[0]-a[0]==pytest.approx(.05) for a,b in zip(t.commands,t.commands[1:]))
    assert c.requests==['forward']
    assert not list((path/'requests').glob('*.json'))
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    assert any(r['event']=='request' and r['accepted'] for r in rows)
    assert any(r['event']=='tick' and r['completed']==1 for r in rows)


def test_stale_ui_lease_zeroes_and_does_not_restart(tmp_path):
    path=directory(tmp_path);clock=Clock();c=Controller()
    t=Transport(path,clock,stop_at=12.,lease_until=10.3)
    fk=SimpleNamespace(sample=lambda q,imu,at:SimpleNamespace(at=at))
    run_step_loop(path,c,fk,t,clock=clock,sleep=clock.sleep)
    assert clock()<14.
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    assert any(r.get('state')=='WAIT_INPUT' and r.get('enabled') for r in rows)
    assert not c.enabled and c.reason=='test_stop'
    assert all(cmd==(0.,0.,0.) for at,cmd in t.commands if at>=11.)


def test_stop_during_wait_clears_clicks_without_nonzero(tmp_path):
    path=directory(tmp_path);clock=Clock();c=Controller();t=Transport(path,clock,stop_at=10.1)
    fk=SimpleNamespace(sample=lambda q,imu,at:SimpleNamespace(at=at))
    run_step_loop(path,c,fk,t,clock=clock,sleep=clock.sleep)
    assert c.requests==[] and all(cmd==(0.,0.,0.) for _,cmd in t.commands)


def test_packets_written_during_read_use_post_read_time_but_genuine_future_is_blocked(tmp_path):
    class DuringRead(Transport):
        def __init__(self,*args,future=False,**kwargs):super().__init__(*args,**kwargs);self.future=future
        def read(self,now):
            self.clock.now=round(self.clock.now+.0001,8)
            stamp=self.clock.now+(.01 if self.future else 0.)
            write_packet(self.path/'heartbeat.json',dict(at=stamp,permitted=True))
            if not list((self.path/'requests').glob('*.json')) and not list((self.path/'processed').glob('*.json')):
                write_packet(self.path/'requests'/'00001.json',dict(at=stamp,direction='forward'))
            if self.clock.now>=10.11 and not (self.path/'stop.json').exists():
                write_packet(self.path/'stop.json',dict(reason='done'))
            return (dict(at=self.clock.now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.]),
                    dict(at=self.clock.now,walk_low=True,real=True))

    accepted=[]
    for future in (False,True):
        path=directory(tmp_path/str(future));clock=Clock();c=Controller()
        fk=SimpleNamespace(sample=lambda q,imu,at:SimpleNamespace(at=at))
        run_step_loop(path,c,fk,DuringRead(path,clock,future=future),clock=clock,sleep=clock.sleep)
        rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
        accepted.append(next(r['accepted'] for r in rows if r['event']=='request'))
    assert accepted==[True,False]


def test_lowstate_gap_waits_zero_cancels_once_and_requires_new_click(tmp_path):
    from igris_object_qp.walk_step_engine import FootSample,StepConfig,StepController
    path=directory(tmp_path);clock=Clock()
    config=StepConfig(zero_dwell_s=.15,settle_dwell_s=.1,max_sample_age_s=.2)
    controller=StepController(config)

    class GapTransport(Transport):
        def __init__(self,*args,**kwargs):super().__init__(*args,stop_at=11.,**kwargs);self.cached=None
        def read(self,now):
            write_packet(self.path/'heartbeat.json',dict(at=now,permitted=True))
            for at,name in ((10.25,'forward'),(10.60,'left'),(10.90,'right')):
                if now==at:write_packet(self.path/'requests'/f'{at}.json',dict(at=now,direction=name))
            if now>=self.stop_at and not (self.path/'stop.json').exists():
                write_packet(self.path/'stop.json',dict(reason='done'))
            if self.cached is None or not 10.30<=now<10.70:
                self.cached=dict(at=now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.])
            return self.cached,dict(at=now,walk_low=True,real=True)

    fk=SimpleNamespace(sample=lambda q,imu,at:FootSample(at,(0.,0.)))
    transport=GapTransport(path,clock)
    run_step_loop(path,controller,fk,transport,clock=clock,sleep=clock.sleep)
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    requests=[r for r in rows if r['event']=='request']
    assert [r['accepted'] for r in requests]==[True,False,True]
    waiting=[r for r in rows if r.get('state')=='WAIT_INPUT' and 10.5<=r.get('at',0)<10.7]
    assert waiting and all(r['enabled'] and r['command']==[0.,0.,0.] for r in waiting)
    assert controller.requested==2 and controller.completed==0 and controller.cancelled==2


@pytest.mark.parametrize('source',['monitor','raw'])
def test_monitor_and_raw_state_staleness_recover_without_disabling(tmp_path,source):
    path=directory(tmp_path);clock=Clock();c=Controller()
    class Gap(Transport):
        def read(self,now):
            decision=walking_readiness(monitor_packet(status=3. if source=='monitor' and 10.2<=now<10.5 else .01))
            write_packet(self.path/'heartbeat.json',dict(at=now,permitted=decision['allowed'],readiness=decision))
            if now>=10.8 and not (self.path/'stop.json').exists():
                write_packet(self.path/'stop.json',dict(reason='done'))
            mode_at=0. if source=='raw' and 10.2<=now<10.5 else now
            return (dict(at=now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.]),
                    dict(at=mode_at,walk_low=True,real=True))
    fk=SimpleNamespace(sample=lambda q,imu,at:SimpleNamespace(at=at))
    run_step_loop(path,c,fk,Gap(path,clock),clock=clock,sleep=clock.sleep)
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    gap=[r for r in rows if r.get('state')=='WAIT_INPUT' and 10.2<=r.get('at',0)<10.5]
    assert gap and all(r['enabled'] and not r['gate'] for r in gap)
    assert all('heartbeat_age_s' in r and 'raw_mode_age_s' in r
               and 'lowstate_age_s' in r and 'invalid_fk_reason' in r for r in gap)
    assert all(r['input_decision']['reason']!='not permitted' for r in gap)
    assert any(r.get('gate') for r in rows if r.get('at',0)>=10.5)


@pytest.mark.parametrize('flag,value,reason_word',[
    ('walk_low',False,'mode'),('real',False,'environment'),
])
def test_fresh_raw_revoke_terminates_but_stale_revoke_only_waits(tmp_path,flag,value,reason_word):
    for stale in (False,True):
        path=directory(tmp_path/f'{flag}-{stale}');clock=Clock();c=Controller()
        class Revoke(Transport):
            def read(self,now):
                write_packet(self.path/'heartbeat.json',dict(at=now,permitted=True))
                if stale and now>=10.3 and not (self.path/'stop.json').exists():
                    write_packet(self.path/'stop.json',dict(reason='done'))
                mode=dict(at=0. if stale else now,walk_low=True,real=True);mode[flag]=value
                return dict(at=now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.]),mode
        fk=SimpleNamespace(sample=lambda q,imu,at:SimpleNamespace(at=at))
        run_step_loop(path,c,fk,Revoke(path,clock),clock=clock,sleep=clock.sleep)
        if stale:
            assert c.reason=='done'
        else:
            assert not c.enabled and reason_word in c.reason


@pytest.mark.parametrize('change,reason_word',[
    ({'torque_on':False},'Torque'),({'estop':True},'E-stop'),
])
def test_fresh_monitor_torque_and_estop_revoke_terminate(tmp_path,change,reason_word):
    path=directory(tmp_path);clock=Clock();c=Controller()
    class Revoke(Transport):
        def read(self,now):
            decision=walking_readiness(monitor_packet(**change))
            write_packet(self.path/'heartbeat.json',dict(at=now,readiness=decision,
                                                         permitted=decision['allowed']))
            return (dict(at=now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.]),
                    dict(at=now,walk_low=True,real=True))
    fk=SimpleNamespace(sample=lambda q,imu,at:SimpleNamespace(at=at))
    run_step_loop(path,c,fk,Revoke(path,clock),clock=clock,sleep=clock.sleep)
    assert not c.enabled and reason_word in c.reason


@pytest.mark.parametrize('change,word',[
    ({'robotstate':3.,'estop':True},'E-stop'),
    ({'robotstate':3.,'torque_on':False},'Torque'),
    ({'status':3.,'mode':'LOW'},'mode'),
])
def test_actual_engine_mixed_freshness_revokes_without_automatic_reenable(tmp_path,change,word):
    from igris_object_qp.walk_step_engine import StepController, FootSample
    path=directory(tmp_path);clock=Clock();c=StepController()
    class Revoke(Transport):
        def read(self,now):
            decision=walking_readiness(monitor_packet(**(change if 10.6<=now<10.9 else {})))
            write_packet(self.path/'heartbeat.json',dict(at=now,readiness=decision))
            for at in (10.5,11.1):
                if now==at:
                    write_packet(self.path/'requests'/f'{at}.json',dict(at=now,direction='forward'))
            return (dict(at=now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.]),
                    dict(at=now,walk_low=True,real=True))
    fk=SimpleNamespace(sample=lambda q,imu,at:FootSample(at,(0.,0.)))
    t=Revoke(path,clock)
    run_step_loop(path,c,fk,t,clock=clock,sleep=clock.sleep)
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    assert [r['accepted'] for r in rows if r['event']=='request']==[True,False]
    assert not c.enabled and c.state=='DISABLED' and word in c.reason
    assert c.requested==c.cancelled==1 and c.completed==0
    assert any(cmd!=(0.,0.,0.) for at,cmd in t.commands if at<10.6)
    assert all(cmd==(0.,0.,0.) for at,cmd in t.commands if at>=10.6)


@pytest.mark.parametrize('change,word',[
    ({'ipc_age_s':.49},'IPC'),({'status':1.99},'status'),
])
def test_actual_engine_zeroes_at_enclosed_snapshot_deadline(tmp_path,change,word):
    from igris_object_qp.walk_step_engine import StepController, FootSample
    path=directory(tmp_path);clock=Clock();c=StepController()
    class CachedHeartbeat(Transport):
        def read(self,now):
            if now<=10.5:
                decision=walking_readiness(monitor_packet(**(change if now==10.5 else {})))
                write_packet(self.path/'heartbeat.json',dict(at=now,readiness=decision))
            for at in (10.5,10.75):
                if now==at:
                    write_packet(self.path/'requests'/f'{at}.json',dict(at=now,direction='forward'))
            if now>=10.9 and not (self.path/'stop.json').exists():
                write_packet(self.path/'stop.json',dict(reason='done'))
            return (dict(at=now,joint_q=[0.]*31,imu_wxyz=[1.,0.,0.,0.]),
                    dict(at=now,walk_low=True,real=True))
    fk=SimpleNamespace(sample=lambda q,imu,at:FootSample(at,(0.,0.)))
    t=CachedHeartbeat(path,clock)
    run_step_loop(path,c,fk,t,clock=clock,sleep=clock.sleep)
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    assert [r['accepted'] for r in rows if r['event']=='request']==[True,False]
    blocked=next(r for r in rows if r['event']=='tick' and r['at']==10.55)
    assert blocked['state']=='WAIT_INPUT' and blocked['enabled']
    assert word in blocked['input_decision']['reason']
    assert blocked['heartbeat_age_s']==pytest.approx(.05)
    assert c.cancelled==1 and any(cmd!=(0.,0.,0.) for _,cmd in t.commands)
    assert all(cmd==(0.,0.,0.) for at,cmd in t.commands if at>=10.55)


def test_initial_missing_data_waits_past_startup_timeout_and_stop_still_works(tmp_path):
    path=directory(tmp_path);clock=Clock();c=Controller()
    class Missing(Transport):
        def read(self,now):
            if now>=16. and not (self.path/'stop.json').exists():
                write_packet(self.path/'stop.json',dict(reason='late stop'))
            return None,None
    fk=SimpleNamespace(sample=lambda *args:pytest.fail('FK must not run'))
    transport=Missing(path,clock)
    run_step_loop(path,c,fk,transport,clock=clock,sleep=clock.sleep,startup_timeout_s=5.)
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    assert any(r.get('at',0)>15. and r.get('state')=='WAIT_INPUT' and r.get('enabled') for r in rows)
    assert all(cmd==(0.,0.,0.) for _,cmd in transport.commands)


def test_construction_close_and_snapshot_never_spawn(tmp_path,monkeypatch):
    import multiprocessing
    monkeypatch.setattr(multiprocessing,'get_context',lambda *a:pytest.fail('unexpected spawn'))
    s=WalkStepSession('profile','xml',tmp_path)
    assert s.snapshot()['state']=='DISABLED'
    s.close()
    assert s.process is None and not list(tmp_path.iterdir())


def test_dds_message_layout_values_and_serialization_only():
    pytest.importorskip('cyclonedds')
    message=walk_message((.25,-.4,.4),7,2_123_000_000)
    assert message.header.seq==7 and message.header.sec==2 and message.header.nanosec==123_000_000
    assert message.twist.linear.x==.25 and message.twist.linear.y==-.4
    assert message.twist.linear.z==message.twist.angular.x==message.twist.angular.y==0
    assert message.twist.angular.z==.4
    restored=type(message).deserialize(message.serialize())
    assert restored==message
    with pytest.raises(ValueError):walk_message((float('nan'),0,0),1,0)


def test_dds_read_real_enum_and_source_order_without_creating_participant():
    pytest.importorskip('cyclonedds')
    from igris_core.transport.cyclone.types import RobotControlState,RobotEnvironment
    transport=WalkDdsTransport.__new__(WalkDdsTransport)
    transport.low_key=transport.mode_key=None;transport.low=transport.mode=None
    transport.low_reader=SimpleNamespace(take=lambda **_:[])
    message=SimpleNamespace(header=SimpleNamespace(seq=1,sec=2,nanosec=0),
        state=RobotControlState.ROBOT_STATE_WALK_LOW,environment=RobotEnvironment.ROBOT_ENV_REAL)
    transport.mode_reader=SimpleNamespace(take=lambda **_:[message])
    _,mode=transport.read(10.)
    assert mode==dict(at=10.,walk_low=True,real=True)
    transport.read(10.1);assert transport.mode['at']==10.
    assert not transport._newer((2,2,0),(1,1,0))
    assert transport._newer((2**32-1,0,0),(0,0,0))


def test_dds_xml_with_spaces_uses_literal_path_before_participant(tmp_path,monkeypatch):
    import os
    from pathlib import Path
    domain=pytest.importorskip('cyclonedds.domain')
    xml=tmp_path/'Robot Agent'/'dds.xml'
    xml.parent.mkdir();xml.write_text('<CycloneDDS/>\n')
    monkeypatch.setenv('CYCLONEDDS_URI','previous-setting')
    reached=[]

    class ParticipantBoundary(Exception):pass

    def inspect_only(domain_id):
        uri=os.environ['CYCLONEDDS_URI']
        assert uri==f'file://{xml.resolve()}'
        assert '%20' not in uri
        assert Path(uri.removeprefix('file://')).read_text()==xml.read_text()
        reached.append(domain_id)
        raise ParticipantBoundary  # No real DDS entity/socket is created.

    monkeypatch.setattr(domain,'DomainParticipant',inspect_only)
    with pytest.raises(ParticipantBoundary):WalkDdsTransport(0,'igris_c_IG17',xml)
    assert reached==[0]


@pytest.mark.parametrize('contents',[None,'','   \n'])
def test_dds_xml_missing_or_empty_fails_before_participant(tmp_path,monkeypatch,contents):
    import os
    domain=pytest.importorskip('cyclonedds.domain')
    xml=tmp_path/'dds.xml'
    if contents is not None:xml.write_text(contents)
    monkeypatch.setenv('CYCLONEDDS_URI','previous-setting')
    monkeypatch.setattr(domain,'DomainParticipant',lambda *_:pytest.fail('DDS must not start'))
    with pytest.raises(FileNotFoundError if contents is None else ValueError):
        WalkDdsTransport(0,'igris_c_IG17',xml)
    assert os.environ['CYCLONEDDS_URI']=='previous-setting'


def test_actual_fk_engine_and_sender_two_queued_steps(tmp_path):
    """Synthetic measured q → actual FK → actual engine → fake writer.

    This is not a dynamic simulator or a validation of physical contact.
    """
    import math
    from test_walk_step_fk import actual_urdf
    from igris_object_qp.walk_step_engine import StepController
    from igris_object_qp.walk_step_fk import FootKinematics

    path=directory(tmp_path);clock=Clock();controller=StepController()
    fk=FootKinematics(actual_urdf())

    class MeasuredTrace(Transport):
        def read(self,now):
            write_packet(self.path/'heartbeat.json',dict(at=now,permitted=True))
            if now>=13.4 and not (self.path/'stop.json').exists():
                write_packet(self.path/'stop.json',dict(reason='test_done'))
            for at,direction in ((10.5,'forward'),(10.7,'turn_left')):
                if now==at:
                    write_packet(self.path/'requests'/f'{at}.json',dict(at=now,direction=direction))
            q=[0.]*31
            # Flex hip/knee/ankle together: the named sole rises ~31 mm
            # without rolling it below the reference floor.
            if 10.6<=now<10.95:q[3],q[6],q[7]=-.4,.8,-.4
            if 12.15<=now<12.55:q[9],q[12],q[13]=-.4,.8,-.4
            return (dict(at=now,joint_q=q,imu_wxyz=[math.sqrt(.5),0,math.sqrt(.5),0]),
                    dict(at=now,walk_low=True,real=True))

    transport=MeasuredTrace(path,clock)
    run_step_loop(path,controller,fk,transport,clock=clock,sleep=clock.sleep)
    rows=[json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    requests=[r for r in rows if r['event']=='request']
    assert len(requests)==2 and all(r['accepted'] for r in requests)
    ticks=[r for r in rows if r['event']=='tick']
    assert controller.requested==controller.completed==2 and controller.cancelled==0
    assert all(r['ready'] for r in ticks if r['state'] in ('WAIT_LIFT','SWING','ZERO'))
    swings=[r for r in ticks if r['state']=='SWING']
    assert {r['active_foot'] for r in swings}=={0,1}
    assert all(r['command']!=[0.,0.,0.] for r in swings)
    first_zero=next(r['at'] for r in ticks if r['completed']==1)
    second_start=next(r['at'] for r in ticks if r['command']==[0.,0.,.4])
    assert second_start-first_zero>=controller.config.zero_dwell_s-1e-9
    assert all(r['command']==[0.,0.,0.] for r in ticks if first_zero<=r['at']<second_start)
    assert any(r['state']=='IDLE' and r['completed']==2 for r in ticks)
