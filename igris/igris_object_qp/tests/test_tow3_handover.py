import numpy as np
import pytest
from igris_object_qp.tow3_handover import Tow3Handover


def test_scalar_outliers_are_conditioned_before_blend():
    h=Tow3Handover(np.zeros(31));h.enable()
    source=np.zeros(31);source[15:29]=h.limits.upper+.1
    previous=h.q.copy()
    for _ in range(120):
        q,status=h.step(source,fresh=True)
        h.limits.validate(q)
        assert np.max(abs(q-previous))<=.5*.02/1.875+1e-12
        assert h.input_event['kind']=='projected'
        assert np.array_equal(q[:15],previous[:15])
        previous=q


@pytest.mark.parametrize('source', [[0.]*14, [float('nan')]*31, ['bad']*31])
def test_invalid_input_holds_and_recovers_with_blend(source):
    h=Tow3Handover(np.zeros(31));h.enable()
    q,status=h.step(source,fresh=True)
    assert status=='INPUT_REJECTED'
    assert np.array_equal(q,np.zeros(31))
    assert h.input_event['kind']=='rejected'
    good=np.zeros(31);good[15]=.2
    q,status=h.step(good,fresh=True)
    assert status=='BLENDING' and np.array_equal(q,np.zeros(31))


def test_explicit_enable_absolute_tracking_and_nonowned_hold():
    initial=np.zeros(31);initial[0]=.3;initial[6]=.2
    h=Tow3Handover(initial);source=np.zeros(31);source[15]=.3
    assert np.array_equal(h.step(source,fresh=True)[0],initial)
    h.enable()
    assert np.array_equal(h.step(source,fresh=True)[0],initial)
    previous=initial
    for _ in range(300):
        q,_=h.step(source,fresh=True)
        assert max(abs(q-previous))*1.875/.02<=.5+1e-9
        assert np.array_equal(q[:15],initial[:15])
        previous=q
    assert abs(q[15]-.3)<1e-9


def test_stale_recovery_and_pause_do_not_jump():
    h=Tow3Handover(np.zeros(31));source=np.zeros(31);source[15]=.2;h.enable()
    for _ in range(80):h.step(source,fresh=True)
    held=h.q.copy()
    assert h.step(None,fresh=False)[1]=='INPUT_HOLD'
    source[15]=-.2
    assert np.array_equal(h.step(source,fresh=True)[0],held)
    h.pause()
    assert np.array_equal(h.step(source,fresh=True)[0],held)
