from types import SimpleNamespace
import pytest
from igris_object_qp.hoist_session import execute_torque_off,HoistSession


class Robot:
    def __init__(self,writer=False,confirm=True):
        self.calls=[];self.writer=writer;self.confirm=confirm
    def status(self):
        return dict(real=True,fresh=True,other_writer=self.writer,
                    input_lowcmd_hz=0,torque_on=not(self.calls and self.confirm))
    def torque_off(self):self.calls.append('torque_off')


def run(robot):
    now=[0.]
    execute_torque_off(robot,clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))


def test_torque_off_only_command_and_confirmation():
    robot=Robot();run(robot)
    assert robot.calls==['torque_off']


def test_other_writer_blocks_off_and_failed_confirmation_not_success():
    robot=Robot(writer=True)
    with pytest.raises(RuntimeError,match='writer not quiet'):run(robot)
    assert not robot.calls
    robot=Robot(confirm=False)
    with pytest.raises(RuntimeError,match='confirmation timed out'):run(robot)
    assert robot.calls==['torque_off']


def test_pending_off_requests_stop_and_does_not_start_second_writer(tmp_path):
    session=HoistSession('profile','xml',tmp_path)
    session.directory=tmp_path/'active';session.directory.mkdir()
    session.process=SimpleNamespace(is_alive=lambda:True)
    session.request_torque_off()
    assert (session.directory/'stop').exists()
    assert session.snapshot()['status']=='STOPPING_FOR_TORQUE_OFF'
    original=session.process
    session.heartbeat()
    assert session.process is original
    with pytest.raises(RuntimeError,match='shutdown pending'):session.start({},trial='resume')


def test_resume_rejects_non_low_even_initialized(tmp_path):
    session=HoistSession('profile','xml',tmp_path)
    packet=dict(kind='READ_ONLY',ipc_age_s=0,robot=dict(fresh=True,real=True,
        initialized=True,torque_on=True,mode='STOP',estop=False,other_writer=False,input_lowcmd_hz=0))
    with pytest.raises(RuntimeError,match='compatible quiet mode'):session.start(packet,trial='resume')
    assert session.process is None


@pytest.mark.parametrize('preset,command',[('HOME','home'),('WALK_STANDBY','standby')])
def test_preset_calls_only_vendor_preset_and_waits_new_feedback(preset,command):
    from igris_object_qp.hoist_session import execute_preset
    now=[0.];calls=[]
    def status():
        return dict(real=True,fresh=True,initialized=True,torque_on=True,estop=False,
            other_writer=False,input_lowcmd_hz=0,mode='HIGH_MOTION_STANDBY',
            home_progress=1,need_to_go_home=False,
            ages_s=dict(lowstate=0.,robotstate=0.,status=0.))
    robot=SimpleNamespace(status=status,go_home=lambda:calls.append('home'),
        set_walkmode_standby=lambda:calls.append('standby'))
    result=execute_preset(robot,preset,lambda:False,clock=lambda:now[0],
        sleep=lambda dt:now.__setitem__(0,now[0]+dt))
    assert calls==[command] and now[0]>0
    assert result==preset+'_CONFIRMED'


def test_preset_blocked_while_command_worker_alive(tmp_path):
    session=HoistSession('profile','xml',tmp_path)
    session.process=SimpleNamespace(is_alive=lambda:True)
    with pytest.raises(RuntimeError,match='제어 종료'):session.request_preset({},'HOME')


def test_explicit_torque_on_does_not_home_or_enter_low():
    from igris_object_qp.hoist_session import execute_preset
    now=[0.];calls=[]
    robot=SimpleNamespace(torque_on=lambda:calls.append('on'),status=lambda:dict(
        real=True,fresh=True,initialized=True,torque_on=bool(calls),estop=False,
        other_writer=False,input_lowcmd_hz=0,mode='STOP',
        ages_s=dict(lowstate=0.,robotstate=0.,status=0.)))
    assert execute_preset(robot,'TORQUE_ON',lambda:False,clock=lambda:now[0],
        sleep=lambda dt:now.__setitem__(0,now[0]+dt))=='TORQUE_ON_CONFIRMED'
    assert calls==['on']
