import numpy as np
import pytest
from test_workflow import make,ready


def finish_blend(f,source):
    for _ in range(202):f.tick(source,fresh=True,dt=.01)


@pytest.mark.parametrize('entry',['handover','pause','gap','arm_hold'])
def test_tow3_connects_without_jump_then_tracks_absolute(entry):
    f=make();ready(f);source=np.full(31,.8)
    if entry!='handover':
        f.action('a',source);finish_blend(f,source)
        if entry=='pause':f.action('a_pause')
        elif entry=='gap':f.tick(None,fresh=False)
        else:f.action('b',source)
        source=np.full(31,-.2)
    held=f.q.copy();f.q[0]=.6;held[0]=.6
    if entry=='handover':f.action('a',source)
    elif entry=='pause':f.action('a_resume',source)
    elif entry=='gap':f.tick(source,fresh=True)
    else:f.action('b',source)
    f.tick(source,fresh=True,dt=.01)
    np.testing.assert_array_equal(f.q,held)
    np.testing.assert_array_equal(f.offset,0.)
    finish_blend(f,source)
    np.testing.assert_allclose(f.q[15:29],source[15:29])
    assert f.q[0]==.6 and f.tow3_blend_start is None
    source[15:29]+=.03;f.tick(source,fresh=True)
    np.testing.assert_allclose(f.q[15:29],source[15:29])


def test_blend_uses_latest_absolute_target_and_pause_freezes():
    f=make();ready(f);f.action('a',np.ones(31))
    for i in range(202):
        target=np.full(31,.7+i*.001)
        f.tick(target,fresh=True,dt=.01)
    np.testing.assert_allclose(f.q[15:29],target[15:29])
    f.action('a_pause');held=f.q.copy()
    finish_blend(f,np.ones(31))
    assert f.state=='PAUSED'
    np.testing.assert_array_equal(f.q,held)


def test_qp_entry_during_tow3_blend_uses_unblended_operator_input():
    f=make();ready(f);raw=np.full(31,.8);f.action('a',raw)
    f.tick(raw,fresh=True);held=f.q.copy()
    f.action('object',raw);f.tick(raw,fresh=True)
    assert f.state=='QP' and f.tow3_blend_start is None
    np.testing.assert_array_equal(f.q,held)
    np.testing.assert_array_equal(f._input(raw)[15:29],raw[15:29])
