import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from igris_object_qp.ready_trial import plan_init_pose, execute_ready


def recording():
    samples=[]
    for t in (0.,.5,1.):
        q=[0.]*31;q[15]=.1*t;q[22]=-.1*t
        samples.append(dict(t_s=t,q31=q))
    return dict(samples=samples,replay_velocity_limit_rad_s=1.)


def test_first_init_replays_but_later_init_only_visits_endpoint():
    r=recording();current=np.zeros(31);current[0]=.4;current[2]=-.1;current[15]=.25
    first=plan_init_pose(r,current)
    later=plan_init_pose(r,current,already_operating=True)
    assert first.direction=='forward' and first.duration==1.
    assert later.direction=='endpoint' and later.duration==.01
    assert np.all(later.poses[:,0]==.1)
    # No detour through the original start (0 rad).
    assert all(.1-1e-9<=q[0]<=.25+1e-9 for q,dt in later.connection)
    class Motion:
        _current_q=list(current)
        _max_velocity_rad_s=.5
        def gains_snapshot(self,joints):return dict.fromkeys(joints,dict(kp=20.,kd=.5))
        def transition_gains(self,*a,**kw):return True
        def servo(self,target,**kw):
            from igris_core import URDF_JOINT_NAMES
            assert set(target)<=set(URDF_JOINT_NAMES[15:29])
            for name,value in target.items():self._current_q[URDF_JOINT_NAMES.index(name)]=value
    m=Motion()
    assert execute_ready(m,later,lambda:False,lambda _:None)=='ENDED'
    assert m._current_q[:15]==list(current[:15])
    assert m._current_q[15:29]==r['samples'][-1]['q31'][15:29]


@pytest.mark.parametrize('working',[False,True])
def test_worker_init_endpoint_and_reverse_reset(tmp_path,monkeypatch,working):
    from igris_object_qp.hoist_session import _ready_tow3_trial
    from igris_object_qp import ready_trial,integrated_handover,tow3_continuous
    from igris_object_qp.simulator_ipc import write_packet
    r=recording();plans=[];events=['ready','ready','goto_home','ready'];sent=0
    class Bridge:
        def __init__(self,held,*a,**kw):
            self.q=np.array(held);self.enabled=False;self.mode='TOW3';self.arm_hold=False
            self.returning=False;self.at_ready=False;self.input_event=None
        def enable(self):self.enabled=True
        def pause(self):self.enabled=False
        def step(self,*a,**kw):return self.q,'PAUSED'
    motion=SimpleNamespace(_current_q=[0.]*31,_max_velocity_rad_s=.5)
    def execute(m,p,*a,**kw):
        plans.append(p)
        m._current_q[15:29]=list(p.poses[-1]);return 'ENDED'
    def report(status,*a):
        nonlocal sent
        if status=='WAIT_TOW3_ENABLE' and sent<len(events):
            if working and sent==0:write_packet(tmp_path/'tow3_control.json',dict(enabled=True))
            sent+=1
            write_packet(tmp_path/'actions.json',dict(events=[dict(id=sent,
                action=events[sent-1],stamp=time.monotonic_ns())]))
    monkeypatch.setattr(integrated_handover,'IntegratedHandover',Bridge)
    monkeypatch.setattr(ready_trial,'execute_ready',execute)
    monkeypatch.setattr(tow3_continuous,'send_handover_target',lambda *a,**kw:True)
    _ready_tow3_trial(motion,[(r['samples'][-1]['q31'][15:29],0.)],tmp_path,
        lambda:len(plans)>=4,report,clock=lambda:0.,qp=object(),skip_ready=True,recording=r)
    assert [getattr(p,'direction','reverse') for p in plans]==[
        'endpoint' if working else 'forward','endpoint','reverse','forward']
    assert json.loads((tmp_path/'ready_result.json').read_text())['status']=='COMPLETED'
