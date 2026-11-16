"""HOME reference provenance and CPU-only command composition regressions."""
import json
import math

import pytest

from igris_object_qp.home_waist_reference import (
    capture_home_waist, validate_home_waist, save_home_waist, load_home_waist,
    configure_home_waist,
)
from igris_object_qp.motor_torque_reference import MOTOR_TORQUE_REFERENCE_NM, motor_load_ratio
from test_walk_low_authority import backend, PolicyOwnedWalkRobot

IDENTITY = dict(namespace='igris_c_IG17', domain_id=0, status_url='ws://robot:18765')


def home_state(**changes):
    q=[0.]*31
    q[1:3]=[.01,-.02]
    state=dict(fresh=True,real=True,initialized=True,torque_on=True,estop=False,
               mode='HIGH_MOTION_STANDBY',home_progress=1,need_to_go_home=False,
               joint_q=q,command_q=[9.]*31,ages_s={'lowstate':.01})
    state.update(changes)
    return state


def test_capture_uses_home_joint_space_not_motor_command_and_roundtrips(tmp_path):
    path=tmp_path/'home_waist_reference.json'
    p=save_home_waist(path,home_state(),IDENTITY)
    assert validate_home_waist(load_home_waist(path,IDENTITY),IDENTITY)==[.01,-.02]
    assert p['reference_rad']!=[9.,9.]
    with pytest.raises(ValueError): load_home_waist(path,{**IDENTITY,'namespace':'other'})
    with pytest.raises(RuntimeError): load_home_waist(tmp_path/'missing',IDENTITY)


@pytest.mark.parametrize('change',[
    {'fresh':False},{'real':False},{'mode':'WALK_LOW'},{'mode':'WALK_HIGH_MOTION_STANDBY'},
    {'home_progress':.8},{'need_to_go_home':True},{'estop':True},{'initialized':False},
    {'torque_on':False},{'ages_s':{}},{'ages_s':{'lowstate':.3}},
    {'ages_s':{'lowstate':float('nan')}},{'ages_s':{'lowstate':True}},
])
def test_invalid_home_capture_does_not_overwrite_previous_reference(tmp_path,change):
    path=tmp_path/'home.json'
    save_home_waist(path,home_state(),IDENTITY); before=path.read_bytes()
    with pytest.raises((ValueError,RuntimeError)):
        save_home_waist(path,home_state(**change),IDENTITY)
    assert path.read_bytes()==before


@pytest.mark.parametrize('key,value',[
    ('reference_rad',[float('nan'),0]),('reference_rad',[True,0]),('reference_rad',[0]),
    ('frame','MJS'),('source','current_walk_pose'),('robot',{}),('axes',['waist_yaw','waist_pitch']),
])
def test_reference_rejects_bad_provenance_or_values(key,value):
    p=capture_home_waist(home_state(),IDENTITY);p[key]=value
    with pytest.raises((ValueError,RuntimeError)):validate_home_waist(p,IDENTITY)


def configured_motion(robot):
    return configure_home_waist(robot.motion(owned_joints=['arms','waist_yaw']),
                                capture_home_waist(home_state(),IDENTITY),IDENTITY)


def test_pjs_waist_home_stays_fixed_across_sag_arm_and_yaw_commands():
    b=backend()
    b.current['joint_q'][1:3]=[.01,-.02]
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5) as robot:
        robot.prepare()
        with configured_motion(robot) as motion:
            assert {1,2}<=motion._validation_axes()
            for roll,pitch,yaw in ((-.05,-.1,.01),(-.09,-.82,-.01)):
                b.current['joint_q'][1:3]=[roll,pitch]
                b.current['joint_q'][7]=.015  # lower-body composition remains unchanged
                motion.servo({'l_shoulder_pitch':.01,'waist_yaw':yaw},duration=3.)
                command=b.published[-1]
                assert command['q'][1:3]==[.01,-.02]
                assert command['q'][0]==yaw and command['q'][15]==.01
                assert command['q'][7]==.015
            assert all(c['q'][1:3]==[.01,-.02] for c in b.published)
            with pytest.raises(ValueError):motion.servo({'waist_pitch':.1},duration=3.)
            with pytest.raises(RuntimeError):motion.set_home_waist_reference(roll=0,pitch=0)
    assert b.holds==0 and b.events.count('detach_overlay')==1


def test_far_from_home_rejected_before_acquire_or_publish():
    b=backend();b.current['joint_q'][2]=-.82
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5) as robot:
        robot.prepare()
        with pytest.raises(RuntimeError,match='HOME waist entry mismatch'):
            with configured_motion(robot):pass
    assert not b.published and 'acquire' not in b.events


def test_missing_home_cannot_configure_and_mjs_is_not_relabelled_pjs():
    b=backend()
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[0]*5) as robot:
        robot.prepare()
        with pytest.raises(RuntimeError):configure_home_waist(robot.motion(),None,IDENTITY)
        with pytest.raises(ValueError,match='PJS'):configured_motion(robot)
    assert not b.published


def test_home_reference_is_included_in_existing_joint_limits():
    b=backend();b.current['joint_q'][1:3]=[10.,10.]
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5) as robot:
        robot.prepare()
        motion=robot.motion()
        with pytest.raises((ValueError,RuntimeError)):
            motion.set_home_waist_reference(roll=10.,pitch=10.)
            with motion:pass
    assert not b.published


def test_same_configuration_without_opt_in_retains_previous_contract():
    b=backend()
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5) as robot:
        robot.prepare()
        with robot.motion() as motion:
            b.current['joint_q'][2]=-.1
            motion.servo({'l_shoulder_pitch':.01},duration=3.)
    assert b.published[-1]['q'][2]==-.1


def test_user_motor_ceiling_numbering_not_joint_pjs_limits():
    assert len(MOTOR_TORQUE_REFERENCE_NM)==31
    for one_based in (4,7,10,13): assert MOTOR_TORQUE_REFERENCE_NM[one_based-1]==150
    for one_based in (5,11): assert MOTOR_TORQUE_REFERENCE_NM[one_based-1]==120
    for one_based in (8,9,14,15): assert MOTOR_TORQUE_REFERENCE_NM[one_based-1]==90
    for one_based in (1,2,3,6,12,16,17,18,19,23,24,25,26): assert MOTOR_TORQUE_REFERENCE_NM[one_based-1]==60
    for one_based in (20,21,22,27,28,29): assert MOTOR_TORQUE_REFERENCE_NM[one_based-1]==8
    assert MOTOR_TORQUE_REFERENCE_NM[29:]==(7.,7.)
    assert motor_load_ratio(26,8.568)==pytest.approx(1.071)
    assert motor_load_ratio(1,-60)==1
    assert motor_load_ratio(26,None) is None
    assert motor_load_ratio(26,math.nan) is None
    with pytest.raises(ValueError):motor_load_ratio(31,8)


def test_entry_rechecks_after_slow_warmup_without_acquiring():
    from igris_core.safety.layers import SafetyReport
    b=backend(); b.current['joint_q'][1:3]=[.01,-.02]
    class DelayedWarmup:
        def warmup(self,q):
            b.current['joint_q'][2]=-.8
            return SafetyReport(True,())
        def check(self,q):return SafetyReport(True,())
        def validate(self,q):return self.check(q)
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5,safety=DelayedWarmup()) as robot:
        robot.prepare()
        with pytest.raises(RuntimeError,match='HOME waist entry mismatch'):
            with configured_motion(robot):pass
    assert not b.published and 'acquire' not in b.events


def test_repeated_home_cache_changes_do_not_change_active_latch(tmp_path):
    b=backend(); b.current['joint_q'][1:3]=[.01,-.02]
    p=capture_home_waist(home_state(),IDENTITY)
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5) as robot:
        robot.prepare()
        motion=configure_home_waist(robot.motion(),p,IDENTITY)
        p['reference_rad'][:]=[.04,.04]
        with motion:
            motion.servo({'l_shoulder_pitch':.01},duration=3.)
            assert b.published[-1]['q'][1:3]==[.01,-.02]


def test_home_callback_runs_before_standby_and_failure_does_not_advance():
    from test_walk_low_authority import preparation_backend
    b=preparation_backend(); events=[]
    with PolicyOwnedWalkRobot(backend=b) as robot:
        def capture(state):
            events.append(list(b.events))
            assert state['mode']=='HIGH_MOTION_STANDBY'
            raise RuntimeError('HOME capture rejected')
        with pytest.raises(RuntimeError,match='HOME capture rejected'):
            robot.prepare_walk_sequence(on_home=capture)
    assert len(events)==1 and 'standby' not in b.events and not b.published


def test_console_home_worker_persists_reference_without_enabling_low(tmp_path,monkeypatch):
    import igris_core
    from pathlib import Path
    from igris_object_qp.console_session import _command_worker
    from igris_object_qp.home_waist_reference import robot_identity
    calls=[]
    class FakeRobot:
        def __init__(self,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def status(self):return home_state(other_writer=False,input_lowcmd_hz=0)
        def initialize(self):calls.append('initialize')
    monkeypatch.setattr(igris_core,'Robot',FakeRobot)
    profile=Path(__file__).parents[1]/'config/ig17.hoist_object_qp.toml'
    folder=tmp_path/'console';folder.mkdir()
    _command_worker(folder,profile,'unused','initialize_home')
    assert calls==['initialize']
    assert json.loads((folder/'status.json').read_text())['status']=='HOME_READY'
    p=load_home_waist(tmp_path/'home_waist_reference.json',robot_identity(profile))
    assert p['reference_rad']==[.01,-.02]
    assert p==json.loads((folder/'home_waist_reference.json').read_text())


@pytest.mark.parametrize('reference_kind',['missing','different','invalid'])
@pytest.mark.parametrize('entry',['attach','from_standby','transition'])
def test_actual_walk_worker_does_not_require_or_latch_home_waist(tmp_path,monkeypatch,reference_kind,entry):
    import sys,time
    from pathlib import Path
    from types import SimpleNamespace
    from igris_object_qp import walk_low_authority,hoist_session
    from igris_object_qp.walk_low_session import _worker
    from igris_object_qp.home_waist_reference import robot_identity
    from igris_object_qp.simulator_ipc import write_packet
    calls=[]
    class FakeMotion:
        def set_home_waist_reference(self,**values):raise AssertionError('Unexpected HOME waist latch')
        def __enter__(self):
            calls.append('motion_enter');return self
        def __exit__(self,*args):pass
    class FakeRobot:
        max_velocity_rad_s=.5
        def __init__(self,**kw):calls.append('robot_construct')
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def status(self):
            state=home_state(mode='WALK_LOW');state['joint_q'][2]=-.000577
            return state
        def activate_from_standby(self):calls.append('activate_walk')
        def prepare(self,**kw):calls.append('attach_walk')
        def prepare_walk_sequence(self,**kw):
            assert 'on_home' not in kw
            calls.append('prepare_sequence');return True
        def motion(self,**kw):
            assert kw['owned_joints']==['arms','waist_yaw','waist_roll','waist_pitch']
            assert kw['exit_policy']=='release_overlay'
            return FakeMotion()
    monkeypatch.setattr(walk_low_authority,'PolicyOwnedWalkRobot',FakeRobot)
    monkeypatch.setitem(sys.modules,'igris_pyroki.object_live',SimpleNamespace(
        LiveObjectController=lambda **kw:SimpleNamespace(elbow_clearance=SimpleNamespace())))
    monkeypatch.setattr(hoist_session,'ready_tow3_trial',lambda *args,**kw:'ENDED')
    profile=Path(__file__).parents[1]/'config/ig17.walk_low_object_qp.toml'
    folder=tmp_path/'walk';folder.mkdir()
    write_packet(folder/'heartbeat.json',dict(at=time.monotonic()))
    reference_path=tmp_path/'home_waist_reference.json'
    if reference_kind=='different':
        state=home_state();state['joint_q'][2]=-.102619
        save_home_waist(reference_path,state,robot_identity(profile))
    elif reference_kind=='invalid':
        reference_path.write_text('{invalid stale cache')
    before=reference_path.read_bytes() if reference_path.exists() else None
    _worker(str(folder),profile,'unused',{'samples':[{'q31':[0.]*31}]},entry=='transition',
            from_standby=entry=='from_standby')
    status=json.loads((folder/'status.json').read_text())
    assert status['status']=='OVERLAY_STOPPED_NO_MODE_COMMAND'
    assert calls==['robot_construct',dict(attach='attach_walk',from_standby='activate_walk',
                                        transition='prepare_sequence')[entry],'motion_enter']
    assert (reference_path.read_bytes() if reference_path.exists() else None)==before
    assert not (folder/'home_waist_reference.json').exists()


def test_unlatched_core_arms_and_yaw_do_not_retarget_or_gate_waist_roll_pitch():
    b=backend();b.current['joint_q'][2]=-.000577
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw']) as motion:
            assert motion._home_waist_reference is None
            assert not {1,2}&motion._validation_axes()
            for pitch in (-.000577,-.15):
                b.current['joint_q'][1:3]=[.01,pitch]
                motion.servo({'l_shoulder_pitch':.01,'waist_yaw':.01},duration=3.)
                assert b.published[-1]['q'][1:3]==[.01,pitch]
                assert b.published[-1]['q'][0]==.01
    assert b.holds==0 and b.events.count('detach_overlay')==1
