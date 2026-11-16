"""Fixed measured pose, bounded arm commands and existing-session dispatch."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from igris_core import URDF_JOINT_NAMES

from igris_object_qp import pre_grasp_pose
from igris_object_qp.console_panel import ConsolePanel
from igris_object_qp.console_session import ConsoleSession
from igris_object_qp.ready_trial import execute_ready
from igris_object_qp.simulator_ipc import read_packet, write_packet


@pytest.fixture
def saved_pose(tmp_path, monkeypatch):
    path=tmp_path/'pre_grasp_pose.json'
    data=dict(schema='igris-pre-grasp-pose-v1',coordinate_space='joint',unit='rad',
              joint_names=list(URDF_JOINT_NAMES[15:29]),
              positions=[-.3,.1,0.,-.6,0.,0.,0.,-.2,-.1,0.,-.7,0.,0.,0.],
              captured_at='2026-10-14T12:34:09.718769+00:00')
    path.write_text(json.dumps(data))
    monkeypatch.setattr(pre_grasp_pose,'DEFAULT_POSE_PATH',path)
    return path,data


def test_saved_target_is_fixed_and_execution_only_commands_arms(saved_pose):
    path,data=saved_pose
    before=path.read_bytes()
    current=[.02]*15+[0.]*14+[.02]*2
    plan=pre_grasp_pose.plan_pre_grasp_pose(current,.25)
    assert plan.direction=='pre_grasp_pose'
    assert plan.connection_velocity==.25
    assert list(plan.poses[-1])==data['positions']
    # Execute against an offline motion sink: no DDS or physical worker.
    class Motion:
        _current_q=current.copy()
        _max_velocity_rad_s=.25
        def gains_snapshot(self,joints):return dict.fromkeys(joints,dict(kp=20.,kd=.5))
        def transition_gains(self,*a,**kw):return True
        def servo(self,target,*,duration,interpolation=None,velocity_limits=None):
            assert set(target)==set(URDF_JOINT_NAMES[15:29])
            if interpolation is not None:
                assert interpolation=='linear'
                assert set(velocity_limits)==set(URDF_JOINT_NAMES[15:29])
            for name,value in target.items():
                index=URDF_JOINT_NAMES.index(name)
                assert abs(value-self._current_q[index])<=.25*duration+1e-9
                self._current_q[index]=value
    motion=Motion()
    assert execute_ready(motion,plan,lambda:False,lambda _:None)=='ENDED'
    assert motion._current_q[15:29]==data['positions']
    assert motion._current_q[:15]==current[:15]
    assert motion._current_q[29:]==current[29:]
    assert path.read_bytes()==before


@pytest.mark.parametrize('mutation',['nan','short','wrong_order','unsafe','motor_space','object'])
def test_bad_saved_targets_are_rejected_before_motion(saved_pose,mutation):
    path,data=saved_pose
    if mutation=='nan':data['positions'][0]=float('nan')
    elif mutation=='short':data['positions'].pop()
    elif mutation=='wrong_order':data['joint_names'].reverse()
    elif mutation=='unsafe':data['positions'][0]=100.
    elif mutation=='object':data['positions']={}
    else:data['coordinate_space']='motor'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):pre_grasp_pose.plan_pre_grasp_pose([0.]*31)


def test_pre_and_post_targets_are_independent(saved_pose,monkeypatch):
    from igris_object_qp import post_grasp_pose
    pre_path,data=saved_pose
    post_path=pre_path.with_name('post_grasp_pose.json')
    other={**data,'schema':'igris-post-grasp-pose-v1','positions':data['positions'].copy()}
    other['positions'][0]=-.4
    post_path.write_text(json.dumps(other))
    monkeypatch.setattr(post_grasp_pose,'DEFAULT_POSE_PATH',post_path)
    before=(pre_path.read_bytes(),post_path.read_bytes())
    pre=pre_grasp_pose.plan_pre_grasp_pose([0.]*31)
    post=post_grasp_pose.plan_post_grasp_pose([0.]*31)
    assert pre.poses[-1,0]==-.3 and post.poses[-1,0]==-.4
    assert (pre.direction,post.direction)==('pre_grasp_pose','post_grasp_pose')
    assert (pre_path.read_bytes(),post_path.read_bytes())==before


@pytest.mark.parametrize('mode',['호이스트','보행 모드'])
def test_button_requires_clearance_and_active_session_then_writes_action(tmp_path,mode):
    root=Path(__file__).parents[1]
    session=ConsoleSession(root/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})
    session.select_mode(mode)
    session.active.directory=tmp_path
    panel=SimpleNamespace(session=session,clear_confirm=SimpleNamespace(value=False))
    with pytest.raises(RuntimeError,match='장애물'):
        ConsolePanel._request(panel,'pre_grasp_pose',{})
    panel.clear_confirm.value=True
    with pytest.raises(RuntimeError,match='연결'):
        ConsolePanel._request(panel,'pre_grasp_pose',{})
    assert not (tmp_path/'actions.json').exists()
    session.active.process=SimpleNamespace(is_alive=lambda:True)
    write_packet(tmp_path/'status.json',dict(status='TOW3_PAUSED'))
    ConsolePanel._request(panel,'pre_grasp_pose',{})
    assert panel.clear_confirm.value is False
    action=read_packet(tmp_path/'actions.json')['events']
    assert len(action)==1 and action[0]['action']=='pre_grasp_pose'
    assert 0<=time.monotonic_ns()-action[0]['stamp']<500_000_000


def test_worker_executes_pre_grasp_and_returns_to_paused_handover(saved_pose,tmp_path,monkeypatch):
    from igris_object_qp.hoist_session import _ready_tow3_trial
    from igris_object_qp import ready_trial,integrated_handover,tow3_continuous
    plans=[];reported=[];bridges=[];sent=False
    class Bridge:
        def __init__(self,held,*a,**kw):
            self.q=np.array(held);self.enabled=False;self.mode='TOW3';self.arm_hold=False
            self.returning=False;self.at_ready=False;self.input_event=None
            bridges.append(self)
        def step(self,*a,**kw):return self.q,'PAUSED'
        def action(self,action):raise AssertionError(f'unhandled pose action: {action}')
    motion=SimpleNamespace(_current_q=[.02]*15+[0.]*14+[.02]*2,_max_velocity_rad_s=.25)
    def execute(m,p,*a,**kw):
        plans.append(p);m._current_q[15:29]=list(p.poses[-1]);return 'ENDED'
    def report(status,*a):
        nonlocal sent
        reported.append(status)
        assert status!='TOW3_READY_REJECTED',a
        if status=='WAIT_TOW3_ENABLE' and not sent:
            sent=True
            write_packet(tmp_path/'actions.json',dict(events=[dict(id=1,
                action='pre_grasp_pose',stamp=time.monotonic_ns())]))
    monkeypatch.setattr(integrated_handover,'IntegratedHandover',Bridge)
    monkeypatch.setattr(ready_trial,'execute_ready',execute)
    monkeypatch.setattr(tow3_continuous,'send_handover_target',lambda *a,**kw:True)
    _ready_tow3_trial(motion,[([0.]*14,0.)],tmp_path,lambda:bool(plans),report,
        clock=lambda:0.,qp=object(),skip_ready=True,recording=dict(samples=[]))
    assert len(plans)==1 and plans[0].direction=='pre_grasp_pose'
    assert motion._current_q[15:29]==saved_pose[1]['positions']
    assert motion._current_q[:15]==[.02]*15 and motion._current_q[29:]==[.02]*2
    assert not bridges[-1].enabled
    assert read_packet(tmp_path/'tow3_control.json')==dict(enabled=False)
    assert read_packet(tmp_path/'ready_result.json')==dict(status='COMPLETED',direction='pre_grasp_pose',error='')
    assert reported[-1]=='WAIT_TOW3_ENABLE'
