from types import SimpleNamespace
import numpy as np
from igris_object_qp.workflow import Workflow,WorkflowInput
from igris_object_qp.ready_pitch import pitch_trajectory
from test_workflow import FakeQP


def test_reset_uses_pitch_ready_endpoint_keeps_waist_and_not_reverse_home():
    f=Workflow(FakeQP(),dict(samples=pitch_trajectory()))
    f.state='QP';f.q[:3]=[.7,.1,-.1];f.q[15:29]=.2
    start=f.q.copy()
    f.action('ready')
    np.testing.assert_array_equal(f.path[0],start[15:29])
    assert len(f.path)==2 and f.path_times[-1]==3
    for _ in range(61):f.tick(None,fresh=False,dt=.05)
    assert f.state=='READY'
    np.testing.assert_array_equal(f.q[:3],start[:3])
    np.testing.assert_allclose(np.rad2deg(f.q[[15,16,18,22,23,25]]),[0,5,-114,0,-5,-114],atol=1e-10)


def test_failed_path_stays_blocked_unless_explicit_visual_review():
    data=dict(samples=pitch_trajectory(),validation=dict(sampled_table_check_passed=False))
    f=Workflow(FakeQP(),data);f.action('ready')
    assert f.state=='HOME' and f.ready_error is not None
    f=Workflow(FakeQP(),data,review_failed_path=True);f.action('ready')
    assert f.state=='MOVING_READY'


def test_paused_input_updates_buttons_and_emits_resume_without_moving():
    f=Workflow(FakeQP(),dict(samples=pitch_trajectory()))
    f.state='TOW3';f.q[15:29]=.2
    inbox=WorkflowInput();inbox.set_state(f.state)
    def send(ms,pressed=False):
        buttons=[0]*8;buttons[4]=int(pressed)
        inbox.receive(SimpleNamespace(received_ns=ms*1000000,sequence=ms,buttons=tuple(buttons),q31=np.zeros(31)))
    send(1000);send(1100);send(1110,True)
    action,_=inbox.actions.get_nowait();assert action=='a_pause'
    f.action(action);inbox.set_state(f.state);held=f.q.copy()
    for ms in range(1120,1230,10):
        send(ms);f.tick(np.ones(31),fresh=True,waist_axis=1,width_axis=1,dt=.01)
    np.testing.assert_array_equal(f.q,held)
    sample,count,_=inbox.snapshot();assert count==14 and sample.buttons[4]==0
    assert sample.sequence==1220 and f.state=='PAUSED'
    send(1230,True);send(1280,True)
    action,_=inbox.actions.get_nowait();assert action=='a_resume'
    f.action(action,np.ones(31));f.tick(np.ones(31),fresh=True,dt=.01)
    assert f.state=='TOW3'
    np.testing.assert_allclose(f.q,held)
