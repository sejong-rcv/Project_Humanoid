import numpy as np
import pytest
from test_workflow import make,ready
from test_workflow_debounce import gate,sample


@pytest.mark.parametrize('mode',['TOW3','QP','ARM_HOLD'])
def test_gap_holds_arms_waist_and_width_then_preserves_mode(mode):
    f=make();ready(f);raw=np.zeros(31);f.action('a',raw)
    if mode in ('QP','ARM_HOLD'):
        f.action('object',raw);f.tick(raw,fresh=True)
    if mode=='ARM_HOLD':f.action('b',raw)
    held=f.q.copy();width=f.qp.width
    pose=None if f.qp.object_pose is None else f.qp.object_pose.copy()
    f.pending_object=True
    for _ in range(3):
        f.tick(raw+1,fresh=False,width_axis=-1,waist_axis=1,dt=.05)
        assert f.state=='INPUT_HOLD'
        np.testing.assert_array_equal(f.q,held)
        assert f.qp.width==width and not f.pending_object
    f.tick(raw+1,fresh=True,width_axis=-1,waist_axis=1,dt=.05)
    assert f.state==mode
    np.testing.assert_array_equal(f.q,held)
    assert f.qp.width==width
    f.tick(raw+1,fresh=True,dt=.01)
    np.testing.assert_allclose(f.q,held)
    if pose is not None:np.testing.assert_array_equal(f.qp.object_pose,pose)


@pytest.mark.parametrize('pause_in_gap',[False,True])
def test_explicit_pause_never_auto_resumes(pause_in_gap):
    f=make();ready(f);raw=np.zeros(31);f.action('a',raw)
    if pause_in_gap:f.tick(None,fresh=False)
    f.action('a_pause');held=f.q.copy()
    assert f.state=='PAUSED' and f.resume_state=='TOW3'
    for fresh in [False,True,False,True]:
        f.tick(raw+1,fresh=fresh,waist_axis=1,width_axis=1)
        assert f.state=='PAUSED'
        np.testing.assert_array_equal(f.q,held)
    f.action('a_resume',raw+1);f.tick(raw+1,fresh=True)
    assert f.state=='TOW3'
    np.testing.assert_allclose(f.q,held)


def test_right_c_during_input_hold_is_explicit_pause_not_resume():
    d=gate()
    assert d.consume(sample(1110,[4]),'INPUT_HOLD')==['a_pause']


def test_left_a_during_input_hold_does_not_toggle_application():
    d=gate()
    assert d.consume(sample(1110,[2]),'INPUT_HOLD')==[]
    assert d.consume(sample(1160,[2]),'INPUT_HOLD')==[]


def test_repeated_gaps_rebase_without_drift():
    f=make();ready(f);raw=np.zeros(31);f.action('a',raw);held=f.q.copy()
    for value in [1.,-1.,.5]:
        f.tick(None,fresh=False)
        f.tick(raw+value,fresh=True)
        f.tick(raw+value,fresh=True)
        np.testing.assert_allclose(f.q,held)
