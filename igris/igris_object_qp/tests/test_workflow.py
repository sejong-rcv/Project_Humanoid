from types import SimpleNamespace
import numpy as np
from igris_object_qp.workflow import Workflow, WorkflowButtons


class FakeQP:
    def __init__(self):
        self.q=np.zeros(31);self.raw=self.q.copy();self.mode='TOW3';self.object_pose=None;self.contacts=None
        self.velocity=np.zeros(14);self.twist=np.zeros(6);self.width=.2
        self.width_rate=0.;self.width_reference_rate=0.
        self.conditioner=SimpleNamespace(reset=lambda:None)
        self.adapter=SimpleNamespace(hand_poses=lambda q:np.array([[1,0,0,0,0,0,0],[1,0,0,0,q[22],0,0]]))
    def state(self):return dict(q=self.q.copy(),mode=self.mode,width_m=self.width,accepted=True,reason='ok')
    def update(self,c,now,dt):
        if c.mode_request=='OBJECT':self.mode='QP';self.object_pose=np.array([1.,0,0,0,.5,0,0])
        if self.mode=='TOW3':self.q=c.q.copy()
        else:self.width+=c.width_axis*dt*.01
        return self.state()


def make():
    q=np.zeros(31);q[15:29]=.3
    return Workflow(FakeQP(),dict(samples=[dict(t_s=0.,q31=np.zeros(31)),dict(t_s=.1,q31=q)]))


def ready(f):
    f.action('ready')
    for _ in range(3):f.tick(None,fresh=False,dt=.05)
    assert f.state=='READY'


def test_home_ready_pause_and_handover_no_jump():
    f=make();assert np.all(f.q==0)
    f.action('a',np.ones(31));assert f.state=='HOME'
    f.action('ready');f.tick(None,fresh=False,dt=.05)
    f.action('a');q=f.q.copy();f.tick(None,fresh=False,dt=.05)
    np.testing.assert_array_equal(q,f.q)
    f.action('a');f.tick(None,fresh=False,dt=.05);assert f.state=='READY'
    q=f.q.copy();f.action('a',np.ones(31));f.tick(np.ones(31),fresh=True,dt=.01)
    np.testing.assert_allclose(q,f.q)


def test_object_hold_waist_and_release_preserve_width():
    f=make();ready(f);raw=np.ones(31);f.action('a',raw)
    f.action('object',raw);f.tick(raw,fresh=True,dt=.01)
    assert f.state=='QP'
    f.action('b',raw);q=f.q.copy();width=f.qp.width
    f.tick(raw+2,fresh=True,width_axis=-1,waist_axis=1,dt=.05)
    assert f.state=='ARM_HOLD' and f.qp.width==width and np.isclose(f.q[0],.02)
    np.testing.assert_array_equal(q[15:29],f.q[15:29])
    pose=f.qp.object_pose.copy()
    f.action('b',raw+2);f.tick(raw+2,fresh=True,dt=.01)
    assert f.state=='QP' and f.qp.width==width
    np.testing.assert_array_equal(pose,f.qp.object_pose)


def test_return_current_arms_keeps_waist_and_ignores_sticks():
    f=make();ready(f);f.q[0]=.8;f.q[15:29]=.9
    f.action('ready');f.tick(np.ones(31),fresh=True,waist_axis=1,dt=.01)
    assert f.q[0]==.8 and np.all(f.q[15:29]>.899)
    for _ in range(61):f.tick(None,fresh=False,dt=.05)
    assert f.state=='READY' and f.q[0]==.8
    np.testing.assert_allclose(f.q[15:29],.3)


def test_stale_holds_then_automatically_reanchors():
    f=make();ready(f);f.action('a',np.zeros(31));q=f.q.copy()
    f.tick(None,fresh=False,dt=.01);assert f.state=='INPUT_HOLD'
    f.tick(np.ones(31),fresh=True,dt=.01);np.testing.assert_array_equal(q,f.q)
    assert f.state=='TOW3'
    f.tick(np.ones(31),fresh=True,dt=.01)
    np.testing.assert_allclose(q,f.q)


def test_ready_waist_only_and_requires_fresh_input():
    f=make();ready(f);raw=np.ones(31);prior=f.q.copy();width=f.qp.width
    f.tick(raw,fresh=True,waist_axis=1,width_axis=-1,dt=.05)
    assert np.isclose(f.q[0],.02) and f.state=='READY'
    np.testing.assert_array_equal(f.q[1:],prior[1:])
    assert f.qp.width==width
    held=f.q.copy()
    f.tick(raw,fresh=False,waist_axis=1,dt=.05)
    np.testing.assert_array_equal(f.q,held)
    f.tick(raw,fresh=True,waist_axis=1,dt=.05)
    assert f.q[0]>held[0]
    f.action('a',raw)
    assert f.state=='TOW3'


def test_c_learning_and_edge_deduplication():
    d=WorkflowButtons()
    def s(t,indices=()):return SimpleNamespace(received_ns=int(t*1e9),buttons=tuple(int(i in indices) for i in range(8)))
    assert d.consume(s(1))==[]
    d.learn_side='left'
    assert d.consume(s(1.01,[0]))==[] and d.c_indices=={0}
    d.consume(s(1.02))
    assert d.consume(s(1.03,[0]))==['ready']
    assert d.consume(s(1.04,[0]))==[]
    assert d.consume(s(3,[2]))==[]


def test_delayed_a_intent_cannot_turn_start_into_pause():
    f=make();ready(f);raw=np.zeros(31)
    f.action('a_start',raw);assert f.state=='TOW3'
    f.action('a_start',raw);assert f.state=='TOW3'
    f.action('a_pause',raw);assert f.state=='PAUSED'
    f.action('a_pause',raw);assert f.state=='PAUSED'
    f.action('a_resume',raw);assert f.state=='TOW3'
