import importlib.util
from pathlib import Path
import pytest
import igris_core
from igris_core import Robot
from igris_object_qp.hoist_session import hold_ready, run_hold
from igris_object_qp.hoist_session import prepare_low


def test_explicit_preparation_runs_home_before_low_without_lowcmd():
    b=fixture_backend('NOT_READY')
    b.current.update(initialized=False,torque_on=False,need_to_go_home=True)
    reports=[]
    with Robot(backend=b) as robot:
        prepare_low(robot,lambda:False,reports.append)
        assert reports==['INITIALIZING_HOME','ENTERING_LOW','READY_LOW']
        assert b.events.index('torque_on') < b.events.index('home') < b.events.index('low')
        assert not b.published


def test_prepare_cancelled_before_commands():
    b=fixture_backend('NOT_READY')
    with Robot(backend=b) as robot:
        with pytest.raises(RuntimeError,match='cancelled'):
            prepare_low(robot,lambda:True,lambda _:None)
    assert not b.published
    assert 'torque_on' not in b.events and 'home' not in b.events


def fixture_backend(mode='LOW'):
    core=Path(igris_core.__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('session_fixture',core/'tests/test_robot.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    return f.FakeBackend(f.state(mode=mode))


def test_ui_gate():
    p=dict(kind='READ_ONLY',ipc_age_s=.1,robot=dict(fresh=True,real=True,mode='LOW',torque_on=True,estop=False,other_writer=False,input_lowcmd_hz=0))
    assert hold_ready(p)
    for key,value in [('mode','NOT_READY'),('torque_on',False),('other_writer',True),('fresh',False)]:
        assert not hold_ready({**p,'robot':{**p['robot'],key:value}})
    assert not hold_ready({**p,'ipc_age_s':1})


def test_hold_worker_path_no_home_torque_or_mode_transition():
    b=fixture_backend();reports=[];count=0
    def stopped():
        nonlocal count
        count+=1
        return count>3
    profile=Path(__file__).resolve().parents[1]/'config/ig17.hoist_object_qp.toml'
    with Robot(config=profile,backend=b,minimum_motion_duration_s=.01) as robot:
        run_hold(robot,stopped,reports.append)
    assert reports==['HOLDING','ENDED']
    assert b.published and b.holds==1
    assert not any(e in b.events for e in ('home','low','torque_on','init'))


def test_attach_rejects_unprepared_robot_without_commands():
    b=fixture_backend('NOT_READY')
    with Robot(backend=b) as robot:
        with pytest.raises(RuntimeError):robot.attach_low()
    assert not b.published and b.holds==0


@pytest.mark.parametrize('mode', ['LOW','STOP'])
def test_enter_low_current_never_homes_or_enables_torque(mode):
    b=fixture_backend(mode)
    with Robot(backend=b) as robot:
        robot.enter_low_current()
        assert robot.status()['mode']=='LOW'
        assert ('low' in b.events)==(mode=='STOP')
        assert not any(e in b.events for e in ('home','torque_on','init'))
        assert not b.published


def test_handover_wait_has_no_experiment_timeout(tmp_path):
    from igris_object_qp.hoist_session import ready_tow3_trial
    class Motion:
        count=0
        _current_q=[0.]*31
        def servo(self,*args,**kwargs):self.count+=1
    m=Motion();clock_value=[0.]
    def clock():clock_value[0]+=1000.;return clock_value[0]
    result=ready_tow3_trial(m,[([0.]*14,.02)],tmp_path,
        lambda:m.count>=4,lambda *args:None,clock=clock,skip_ready=True)
    assert result=='CANCELLED' and m.count==4
    assert clock_value[0]>120.
