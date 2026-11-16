import numpy as np
import pytest
from igris_object_qp.ready_trial import plan_timed_ready, execute_ready
from igris_core import URDF_JOINT_NAMES


def recording(count=1001):
    times=np.linspace(0,1.003,count)
    rows=[]
    for t in times:
        q=np.zeros(31);q[15]=.1*t/times[-1]
        rows.append(dict(t_s=float(t),q31=q.tolist()))
    return dict(samples=rows)


@pytest.mark.parametrize('reverse',[False,True])
def test_absolute_timeline_forward_reverse_and_arms_only(reverse):
    r=recording();origin=np.array(r['samples'][-1 if reverse else 0]['q31'])
    plan=plan_timed_ready(r,origin,reverse=reverse)
    assert not plan.connection
    assert plan.duration==1.003
    clock=[0.];sent=[]
    class Motion:
        def servo(self,target,*,duration,interpolation,velocity_limits):
            assert interpolation=='linear' and duration==.01
            assert velocity_limits==dict.fromkeys(URDF_JOINT_NAMES[15:29],plan.velocity)
            assert set(target)==set(URDF_JOINT_NAMES[15:29])
            clock[0]+=duration+.0001  # Simulate per-call overhead, not per-source-row delay.
            sent.append(target[URDF_JOINT_NAMES[15]])
    assert execute_ready(Motion(),plan,lambda:False,lambda _:None,clock=lambda:clock[0])=='ENDED'
    assert 1.003<=clock[0]<1.024
    assert len(sent)<105  # Not 1000 source samples * 20ms.
    assert sent[-1]==pytest.approx(0. if reverse else .1)
    assert np.all(np.diff(sent)<=0 if reverse else np.diff(sent)>=0)


def test_duration_not_sample_count_and_connection_separate():
    a=plan_timed_ready(recording(1001),np.zeros(31))
    b=plan_timed_ready(recording(11),np.zeros(31))
    assert len(a)==len(b) and a.duration==b.duration
    q=np.zeros(31);q[15]=.2
    c=plan_timed_ready(recording(),q)
    assert c.connection and c.duration==a.duration
    assert c.connection[-1][0][0]==0.


def test_preflight_rejects_infeasible_speed_before_commands():
    with pytest.raises(ValueError,match='original timing requires'):
        plan_timed_ready(recording(),np.zeros(31),velocity=.01)


def test_stop_and_projection():
    p=plan_timed_ready(recording(),np.zeros(31))
    class Motion:
        def servo(self,*args,**kw):return {'boundary_projected':True}
    assert execute_ready(Motion(),p,lambda:True,lambda _:None,clock=lambda:0.)=='CANCELLED'
    with pytest.raises(RuntimeError,match='projected'):
        execute_ready(Motion(),p,lambda:False,lambda _:None,clock=lambda:0.)


@pytest.mark.parametrize('reverse',[False,True])
def test_large_delay_extends_timeline_without_catchup_jump(reverse,caplog):
    r=recording()
    origin=np.array(r['samples'][-1 if reverse else 0]['q31'])
    p=plan_timed_ready(r,origin,reverse=reverse);clock=[0.];calls=[]
    class Motion:
        def servo(self,target,**kw):
            calls.append([target[n] for n in URDF_JOINT_NAMES[15:29]])
            clock[0]+=kw['duration']+(.49 if len(calls)==1 else 0.)
    assert execute_ready(Motion(),p,lambda:False,lambda _:None,clock=lambda:clock[0])=='ENDED'
    assert clock[0]>=p.duration+.49
    np.testing.assert_allclose(calls,p.playback_poses[1:])
    assert np.max(np.abs(np.diff(np.vstack([p.poses[0],calls]),axis=0)))/.01<=p.velocity
    assert 'timeline extended, no catch-up jump' in caplog.text


def test_cancel_after_delayed_packet_does_not_send_more():
    p=plan_timed_ready(recording(),np.zeros(31));clock=[0.];calls=[]
    class Motion:
        def servo(self,*args,**kw):calls.append(kw);clock[0]+=.5
    assert execute_ready(Motion(),p,lambda:bool(calls),lambda _:None,clock=lambda:clock[0])=='CANCELLED'
    assert len(calls)==1


def test_operator_allowance_is_per_command_and_connection_stays_slow():
    from igris_object_qp.ready_trial import plan_operator_ready
    origin=np.zeros(31);origin[15]=1.
    p=plan_operator_ready(recording(),origin,velocity=.2)
    assert p.velocity==1.5 and p.connection_velocity==.2
    previous=origin[15:29]
    for q,dt in p.connection:
        assert 1.875*np.max(np.abs(np.asarray(q)-previous))/dt<=.2+1e-9
        previous=np.asarray(q)
    clock=[0.];commands=[]
    class Motion:
        _max_velocity_rad_s=.2
        def gains_snapshot(self,joints):return dict.fromkeys(joints,dict(kp=200.,kd=5.))
        def transition_gains(self,gains,**kwargs):return True
        def servo(self,target,*,duration,**kwargs):
            commands.append(kwargs);clock[0]+=duration
    motion=Motion()
    execute_ready(motion,p,lambda:False,lambda _:None,clock=lambda:clock[0])
    assert all('velocity_limits' not in c for c in commands[:len(p.connection)])
    assert all(c['velocity_limits']==dict.fromkeys(URDF_JOINT_NAMES[15:29],1.5)
               for c in commands[len(p.connection):])
    assert motion._max_velocity_rad_s==.2


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('offset', [-.03, .03])
def test_real_core_stream_rebases_stale_entry_at_one_rad_limit(reverse, offset):
    """Use actual Core Motion._stream, not a fake servo that skips its guards."""
    from copy import deepcopy
    from igris_core import Robot
    from igris_object_qp.ready_trial import plan_operator_ready

    class Backend:
        now=100.
        def __init__(self):
            self.published=[]
            self.current=dict(fresh=True,real=True,environment='ROBOT_ENV_REAL',
                initialized=True,torque_on=True,estop=False,mode='WALK_LOW',
                other_writer=False,input_lowcmd_hz=0,kinematic_modes=[0,0,0,1,1],
                motor_q=[0.]*31,joint_q=[0.]*31,command_q=[0.]*31,
                motor_dq=[0.]*31,joint_dq=[0.]*31,kp=[10.]*31,kd=[.5]*31)
        def connect(self):pass
        def close(self):pass
        def clock(self):return self.now
        def sleep_until(self,t):self.now=t
        def snapshot(self):return deepcopy(self.current)
        def wait_walk_low(self,seconds):self.now+=seconds
        def require_quiet(self,seconds):pass
        def acquire(self,**kwargs):pass
        def publish(self,command):
            self.published.append((self.now,deepcopy(command)))
            self.current.update(motor_q=list(command['q']),joint_q=list(command['q']),
                command_q=list(command['q']),kp=list(command['kp']),kd=list(command['kd']))
        def hold(self):self.current['mode']='STOP'

    r=recording(11)
    r['replay_velocity_limit_rad_s']=1.
    stale=np.zeros(31);stale[23]=offset
    plan=plan_operator_ready(r,stale,velocity=.5,reverse=reverse)
    backend=Backend()
    with Robot(backend=backend,kinematic_modes=[0,0,0,1,1],safety='limits',
               walk_low_max_velocity_rad_s=1.,walk_low_minimum_motion_duration_s=.01) as robot:
        robot.prepare(mode='walk_low')
        with robot.motion(owned_joints='arms',tracking_error_gate=False,sender_gap_gate=False) as motion:
            motion._manufacturer_internal_walk=True
            # Old executor immediately sent this stale pre-warmup entry target.
            with pytest.raises(ValueError,match='r_shoulder_roll trajectory exceeds 1 rad/s'):
                arms,dt=plan.connection[0]
                motion.servo(dict(zip(URDF_JOINT_NAMES[15:29],arms)),duration=dt)
            assert not backend.published
            outcome=execute_ready(motion,plan,lambda:False,lambda _:None,clock=backend.clock)
            assert outcome=='ENDED'
            assert plan.connection_origin_q31==[0.]*31
            np.testing.assert_allclose(motion._current_q[15:29],r['samples'][0 if reverse else -1]['q31'][15:29])
            assert all(frame['q'][23]==0 for _,frame in backend.published)
            assert all(frame['q'][:15]+frame['q'][29:]==[0.]*17 for _,frame in backend.published)


def test_converted_recording_carries_its_replay_limit():
    from igris_object_qp.ready_trial import plan_operator_ready
    r=recording(11);r['replay_velocity_limit_rad_s']=.2
    assert plan_operator_ready(r,np.zeros(31)).velocity==.2
    r['replay_velocity_limit_rad_s']=1.6
    with pytest.raises(ValueError,match='replay velocity'):
        plan_operator_ready(r,np.zeros(31))
