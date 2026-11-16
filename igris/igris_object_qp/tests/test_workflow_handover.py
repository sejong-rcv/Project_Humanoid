import numpy as np
from types import SimpleNamespace
from test_workflow import make, ready
from igris_object_qp.workflow import WorkflowButtons

def test_verified_c_and_right_b():
    for index,actions in [(0,['ready']),(4,[]),(5,['tow3'])]:
        d=WorkflowButtons()
        d.consume(SimpleNamespace(received_ns=1_000_000_000,buttons=(0,)*8))
        assert d.consume(SimpleNamespace(received_ns=1_010_000_000,
            buttons=tuple(int(i==index) for i in range(8))))==actions

def test_rejected_qp_hands_back_without_jump():
    f=make();ready(f);raw=np.ones(31);f.action('a',raw)
    f.action('object',raw);f.tick(raw,fresh=True)
    update=f.qp.update
    f.qp.update=lambda *a:dict(accepted=False,reason='infeasible')
    held=f.q.copy();f.tick(raw,fresh=True)
    assert f.state=='TOW3' and f.last_qp['accepted']
    np.testing.assert_array_equal(f.q,held)
    f.qp.update=update;f.tick(raw,fresh=True)
    np.testing.assert_array_equal(f.q,held)

def test_right_b_and_yaw_in_both_modes():
    f=make();ready(f);raw=np.ones(31);f.action('a',raw)
    f.tick(raw,fresh=True,waist_axis=1,dt=.05)
    assert np.isclose(f.q[0],.02)
    f.action('object',raw);f.tick(raw,fresh=True,waist_axis=1,dt=.05)
    assert np.isclose(f.q[0],.04)
    held=f.q.copy();f.action('tow3',raw);f.tick(raw,fresh=True)
    assert f.state=='TOW3'
    np.testing.assert_array_equal(f.q,held)
