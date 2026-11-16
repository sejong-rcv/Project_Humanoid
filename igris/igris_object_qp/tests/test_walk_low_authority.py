import importlib.util
from pathlib import Path

import igris_core
import pytest
from igris_object_qp.walk_low_authority import PolicyOwnedWalkRobot


spec = importlib.util.spec_from_file_location(
    'policy_fixture', Path(igris_core.__file__).resolve().parents[1]/'tests/test_robot.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class PolicyBackend(fixture.FakeBackend):
    def detach_overlay(self):
        self.events.append('detach_overlay')


def test_walk_preserves_profile_specific_arm_gains_without_leg_hold():
    import tomllib
    root=Path(__file__).parents[1]/'config'
    hoist=tomllib.loads((root/'ig17.hoist_object_qp.toml').read_text())
    walk=tomllib.loads((root/'ig17.walk_low_object_qp.toml').read_text())
    for key in ('safety','boundary_policy','safe_set_coefficient','gain_profile'):
        assert walk['motion'][key]==hoist['motion'][key]
    for joint,gains in walk['motion']['gains'].items():
        if 'wrist' in joint:
            assert gains == {'kp': 20., 'kd': 3.}
        elif 'elbow' in joint:
            assert gains == {'kp': 100., 'kd': 5. if joint.startswith('left_') else 3.}
        else:
            assert gains == hoist['motion']['gains'][joint]
    for key in ('lowstate_stale_policy','lowstate_disconnect_after_s','robotstate_stale_after_s','status_stale_after_s'):
        assert walk['robot'][key]==hoist['robot'][key]
    assert walk['motion']['safety']=='limits'
    assert walk['motion']['kinematic_modes']==[1]*5
    assert walk['motion']['walk_low_owned_joints']==['arms']


def test_walk_can_command_tow_waist_without_joint_hold():
    b=backend()
    with PolicyOwnedWalkRobot(backend=b) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            motion.servo({'waist_yaw':.01,'waist_roll':.02,'waist_pitch':-.03},duration=3.)
    assert b.published[-1]['q'][0]==.01
    assert b.published[-1]['q'][1:3]==[.02,-.03]
    assert b.holds==0


def test_walk_profile_accepts_tow_short_command_durations():
    profile=Path(__file__).parents[1]/'config/ig17.walk_low_object_qp.toml'
    b=backend()
    with PolicyOwnedWalkRobot(config=profile,backend=b) as robot:
        robot.prepare()
        assert robot.walk_low_minimum_motion_duration_s == .01
        motion=robot.motion()
        assert motion._minimum_motion_duration_s == .01
        for duration in (.01,.02):
            assert motion._duration(duration,minimum=motion._minimum_motion_duration_s)==duration


def test_walk_boundary_projection_continues_and_reports():
    from igris_core.safety.layers import SafetyReport, SafetyViolation
    class CollisionLayer:
        def warmup(self,q): return self.check(q)
        def check(self,q):
            safe=q[15]>=-.1
            return SafetyReport(safe,() if safe else ('test_collision_margin',),
                                .01 if safe else -.001,boundary_recoverable=not safe)
        def validate(self,q):
            report=self.check(q)
            if not report.accepted: raise SafetyViolation('test collision')
            return report
    b=backend();events=[]
    with PolicyOwnedWalkRobot(backend=b,safety=CollisionLayer(),boundary_policy='project') as robot:
        robot.prepare()
        with robot.motion() as motion:
            motion._boundary_result_observer=events.append
            result=motion.servo({'left_shoulder_pitch':-.2},duration=3.)
            assert result['boundary_projected']
            assert result['reason']=='test_collision_margin'
            assert result['min_collision_distance_m']==-.001
            assert not motion._truncated
            assert 'detach_overlay' not in b.events
            motion.servo({'left_shoulder_pitch':0.},duration=3.)
            assert motion._current_q[15]==0.
            assert all(command['q'][15]>=-.100001 for command in b.published)
    assert events and len(events[0]['requested_target_q'])==31
    assert b.holds==0
    assert b.events.count('detach_overlay')==1


def backend():
    frame = dict(q=[0.]*31, dq=[.1]*31, tau=[.02]*31,
                 kp=[11.]*31, kd=[.7]*31, kinematic_modes=[1]*5)
    return PolicyBackend(fixture.state(mode='WALK_LOW', other_writer=True,
        external_lowcmd=frame, external_lowcmd_age_s=.01))


def test_walk_attach_first_frame_uses_measured_contact_pose():
    b=backend()
    b.current['command_q'][17]=-.64
    b.current['motor_q'][17]=b.current['joint_q'][17]=-.4
    b.current['command_q'][24]=.64
    b.current['motor_q'][24]=b.current['joint_q'][24]=.4
    b.current['joint_q'][0]=-1.266
    b.current['motor_q'][0]=.5
    b.current['joint_q'][20]=.06
    b.current['motor_q'][20]=.4
    with PolicyOwnedWalkRobot(backend=b,kinematic_modes=[1]*5,
                             walk_low_minimum_motion_duration_s=.01) as robot:
        robot.prepare()
        with robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch']) as motion:
            assert motion._initial_position_source == 'measured'
            motion.wait(.02)
    for command in b.published:
        assert command['q'][17] == -.4 and command['q'][24] == .4
        assert command['q'][0] == -1.266 and command['q'][20] == .06
    assert b.holds == 0 and b.published


@pytest.mark.parametrize('fault', ['none', 'stale', 'mode', 'publisher', 'before_motion'])
def test_every_exit_detaches_without_global_hold(fault):
    b = backend()
    with PolicyOwnedWalkRobot(backend=b) as robot:
        robot.prepare()
        if fault == 'before_motion':
            pass  # Outer Robot exit must also be command-free.
        else:
            def run():
                with robot.motion(owned_joints=['arms']) as motion:
                    if fault == 'stale': b.current['fresh'] = False
                    if fault == 'mode': b.current['mode'] = 'STOP'
                    if fault == 'publisher':
                        def failed(command): raise RuntimeError('publish failed')
                        b.publish = failed
                    motion.servo({'l_shoulder_pitch': .01}, duration=3.)
            if fault == 'none': run()
            else:
                with pytest.raises(RuntimeError): run()
    assert b.holds == 0
    assert b.events.count('detach_overlay') == 1
    assert not set(b.events) & {'hold', 'stop', 'home', 'low', 'walk', 'torque_on', 'init'}


def test_internal_walk_uses_normal_lowcmd_and_rejects_nonarm_targets():
    b = backend()
    with PolicyOwnedWalkRobot(backend=b) as robot:
        robot.prepare()
        for kwargs in ({'owned_joints':['legs']}, {'owned_joints':['neck']},
                       {'exit_policy':'hold'}, {'hoist_leg_hold':True}):
            with pytest.raises(ValueError): robot.motion(**kwargs)
        with robot.motion() as motion:
            with pytest.raises(ValueError): motion.servo({'waist_yaw':.1}, duration=1.)
            motion.servo({'l_shoulder_pitch':.01}, duration=3.)
        for output in b.published:
            for key in ('dq','tau'):
                for axis in [*range(15),29,30]:
                    assert output[key][axis] == 0.


def test_internal_walk_without_external_frame_sends_and_detaches():
    b=backend()
    b.current.update(other_writer=False,external_lowcmd=None,external_lowcmd_age_s=None)
    with PolicyOwnedWalkRobot(backend=b) as robot:
        robot.prepare()
        with robot.motion() as motion:
            motion.servo({'l_shoulder_pitch':.01},duration=3.)
    assert b.published
    assert b.holds==0
    assert b.events.count('detach_overlay')==1
    assert not set(b.events)&{'home','walk','low','standby','torque_on'}


@pytest.mark.parametrize('method', ['initialize', 'torque_on', 'torque_off', 'hold_position',
                                  'motion_stop', 'enter_low_current', 'attach_low'])
def test_vendor_services_forbidden(method):
    b = backend()
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError): getattr(robot, method)()
    assert not b.published and b.holds == 0


def test_attach_rejects_inactive_policy_without_mode_commands():
    b = backend(); b.current['mode'] = 'STOP'
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError, match='manufacturer console'): robot.prepare()
    assert not b.published and b.holds == 0 and 'walk' not in b.events


def test_failed_detach_does_not_fall_back_to_hold():
    b = backend()
    def fail():
        b.events.append('detach_overlay')
        raise RuntimeError('detach failed')
    b.detach_overlay = fail
    with pytest.raises(RuntimeError, match='detach failed'):
        with PolicyOwnedWalkRobot(backend=b) as robot:
            robot.prepare()
            with robot.motion(): pass
    assert b.holds == 0 and b.events.count('detach_overlay') == 1


def test_transport_detach_needs_no_snapshot_or_service():
    from igris_core.transport.base import DdsBackendBase
    b = DdsBackendBase()
    called = []
    b._drop_publisher = lambda: called.append('drop')
    def forbidden(*args): raise AssertionError('service/telemetry accessed')
    b.snapshot = b.command = forbidden
    b.detach_overlay()
    assert called == ['drop']


def test_mode_change_during_attach_never_enters_home_fallback():
    b = backend()
    def changed(settle):
        b.current['mode'] = 'STOP'
    b.wait_walk_low = changed
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError): robot.prepare()
    assert b.holds == 0 and b.events.count('detach_overlay') == 1
    assert not set(b.events) & {'home','standby','walk','hold','stop'}


def preparation_backend():
    b = backend()
    b.current.update(mode='STOP', other_writer=False, home_progress=0, need_to_go_home=True)
    original_snapshot = b.snapshot
    def observed_manufacturer_transition():
        if b.current['mode'] == 'WALK_HIGH_MOTION_STANDBY':
            b.current['mode'] = 'WALK_LOW'  # External GUI action, not our service.
        return original_snapshot()
    b.snapshot = observed_manufacturer_transition
    return b


def test_explicit_home_standby_walk_sequence_without_lowcmd_or_low():
    b = preparation_backend(); reports=[]
    with PolicyOwnedWalkRobot(backend=b) as robot:
        assert robot.prepare_walk_sequence(report=reports.append)
        assert robot.status()['prepared_mode'] == 'walk_low'
    services=[event for event in b.events if isinstance(event,str)]
    assert services == ['connect','home','standby','detach_overlay','close']
    assert reports == ['HOMING','ENTERING_WALK_STANDBY','WAIT_MANUFACTURER_WALK_LOW']
    assert not b.published and b.holds == 0
    assert 'acquire' not in b.events


@pytest.mark.parametrize('method', ['command','wait_home','wait_walk_standby','wait_walk_low'])
def test_preparation_error_never_falls_back_to_joint_hold(method):
    b=preparation_backend()
    def fail(*args,**kwargs): raise RuntimeError('fixture failure')
    setattr(b,method,fail)
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError,match='fixture failure'):
            robot.prepare_walk_sequence()
    assert b.holds == 0 and not b.published
    assert b.events.count('detach_overlay') == 1
    assert not any(event in b.events for event in ('hold','stop','low','acquire'))


def test_cancel_after_home_sends_no_standby_or_stop():
    b=preparation_backend()
    with PolicyOwnedWalkRobot(backend=b) as robot:
        assert not robot.prepare_walk_sequence(stopped=lambda:'home' in b.events)
    assert 'home' in b.events and 'standby' not in b.events
    assert not b.published and b.holds == 0


def test_confirmed_home_is_not_repeated():
    b=preparation_backend()
    b.current.update(mode='HIGH_MOTION_STANDBY',home_progress=1,need_to_go_home=False)
    with PolicyOwnedWalkRobot(backend=b) as robot:
        assert robot.prepare_walk_sequence()
    assert 'home' not in b.events and 'standby' in b.events and 'walk' not in b.events


def test_new_console_explicitly_enables_walk_without_low():
    b=preparation_backend()
    b.current.update(mode='HIGH_MOTION_STANDBY',home_progress=1,need_to_go_home=False)
    with PolicyOwnedWalkRobot(backend=b) as robot:
        assert robot.prepare_walk_sequence(enable_walk=True)
    assert [e for e in b.events if isinstance(e,str)] == ['connect','standby','walk','detach_overlay','close']
    assert not b.published and b.holds==0


def test_split_standby_preset_does_not_enable_walk():
    from igris_object_qp.console_session import execute_console_command
    from igris_core import Robot
    b=backend();b.current.update(mode='HIGH_MOTION_STANDBY',other_writer=False,
                                home_progress=1,need_to_go_home=False)
    with Robot(backend=b) as robot:
        assert execute_console_command(robot,'walk_standby')=='WALK_STANDBY_READY'
    assert 'standby' in b.events
    assert not set(b.events)&{'home','walk','low','acquire','hold'}
    assert not b.published


@pytest.mark.parametrize('mode,completed', [
    ('WALK_HIGH_MOTION_STANDBY',False),('HIGH_MOTION_STANDBY',True)])
def test_split_walk_button_sends_only_walk_after_standby(mode,completed):
    b=backend();b.current.update(mode=mode,other_writer=False,
                                home_progress=1,need_to_go_home=False)
    with PolicyOwnedWalkRobot(backend=b) as robot:
        robot.activate_from_standby(standby_completed=completed)
    assert 'walk' in b.events
    assert not set(e for e in b.events if isinstance(e,str))&{'home','standby','low','acquire','hold'}
    assert not b.published


def test_split_walk_button_refuses_nonstandby():
    b=backend();b.current.update(mode='HIGH_MOTION_STANDBY',other_writer=False,
                                home_progress=1,need_to_go_home=False)
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError,match='Standby'):robot.activate_from_standby()
    assert 'walk' not in b.events


@pytest.mark.parametrize('field,value', [('mode','STOP'),('home_progress',.5),
    ('need_to_go_home',True),('torque_on',False),('initialized',False),
    ('estop',True),('fresh',False),('other_writer',True)])
def test_completed_standby_receipt_cannot_bypass_execution_checks(field,value):
    b=backend();b.current.update(mode='HIGH_MOTION_STANDBY',other_writer=False,
                                home_progress=1,need_to_go_home=False)
    b.current[field]=value
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError):robot.activate_from_standby(standby_completed=True)
    assert 'walk' not in b.events and not b.published


def test_standby_is_rechecked_after_quiet_wait():
    b=backend();b.current.update(mode='HIGH_MOTION_STANDBY',other_writer=False,
                                home_progress=1,need_to_go_home=False)
    b.require_quiet=lambda seconds:b.current.update(mode='STOP')
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError,match='Standby'):
            robot.activate_from_standby(standby_completed=True)
    assert 'walk' not in b.events and not b.published


def test_waiting_for_manufacturer_can_cancel_without_walk_command(monkeypatch):
    b=preparation_backend()
    b.snapshot=lambda:dict(b.current)
    polls=[]
    monkeypatch.setattr('igris_object_qp.walk_low_authority.time.sleep',lambda dt:polls.append(dt))
    with PolicyOwnedWalkRobot(backend=b) as robot:
        assert not robot.prepare_walk_sequence(stopped=lambda:len(polls)>=3)
    assert len(polls)==3
    assert not b.published and b.holds==0
    assert not any(e in b.events for e in ('walk','low','stop','hold','acquire'))


@pytest.mark.parametrize('field,value', [('torque_on',False),('initialized',False),
                                       ('mode','WALK_LOW'),('other_writer',True)])
def test_preparation_rejects_without_services(field,value):
    b=preparation_backend();b.current[field]=value
    with PolicyOwnedWalkRobot(backend=b) as robot:
        with pytest.raises(RuntimeError):robot.prepare_walk_sequence()
    assert not b.published and b.holds == 0
    assert not any(event in b.events for event in ('home','standby','walk','init','torque_on'))
