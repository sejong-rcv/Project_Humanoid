import numpy as np
import pytest
from igris_object_qp.core_limits import CoreArmLimits
from test_workflow import make, ready


def test_recorded_rejection_corrected_without_changing_other_axes():
    limits=CoreArmLimits();q=np.zeros(31);q[20:22]=(.692658,-.398243)
    with pytest.raises(ValueError):limits.validate(q)
    out,info=limits.project_wrist_target(q)
    limits.validate(out)
    assert info['applied'] and info['coefficient']==.95
    assert info['correction_rad'][0]>0 and info['correction_rad'][1]==0
    other=np.setdiff1d(np.arange(31),[20,21,27,28])
    np.testing.assert_array_equal(out[other],q[other])
    np.testing.assert_array_equal(q[20:22],(.692658,-.398243))


def test_random_targets_and_convex_interpolation_stay_inside():
    limits=CoreArmLimits();rng=np.random.default_rng(5)
    previous=np.zeros(31)
    for _ in range(200):
        raw=np.zeros(31);raw[[20,21,27,28]]=rng.uniform(-2,2,4)
        out,_=limits.project_wrist_target(raw);limits.validate(out)
        # Manufacturer float32 wire representation must also remain valid.
        limits.safe_set.validate(out.astype(np.float32),limits.kinematic_modes,active_axes=range(15,29))
        for t in (.1,.5,.9):limits.validate(previous+t*(out-previous))
        again,_=limits.project_wrist_target(out)
        np.testing.assert_allclose(again,out,atol=1e-12)
        previous=out
    q=np.zeros(31);out,info=limits.project_wrist_target(q)
    np.testing.assert_array_equal(q,out);assert not info['applied']


def test_workflow_blend_and_right_b_use_safe_tow3_output():
    f=make();ready(f);f.qp.joint_limits=CoreArmLimits()
    f.q[:]=0;f.qp.q[:]=0  # Fake READY fixture otherwise uses invalid positive elbows.
    raw=np.zeros(31);raw[20:22]=(.692658,-.398243)
    f.action('a',raw)
    for _ in range(45):
        f.tick(raw,fresh=True,dt=.05)
        f.qp.joint_limits.validate(f.q)
    assert f.last_qp['tow3_wrist_projection']['applied']
    assert 'wrist PJS' in f.reason
    held=f.q.copy();f.action('b',raw);f.tick(raw*2,fresh=True)
    np.testing.assert_array_equal(f.q,held)
    f.action('tow3',raw);f.tick(raw,fresh=True)
    np.testing.assert_allclose(f.q,held)


def test_invalid_vector_fails_closed():
    limits=CoreArmLimits()
    for q in ([0]*30,[float('nan')]*31,[float('inf')]*31):
        with pytest.raises(ValueError):limits.project_wrist_target(q)


def test_shared_teleop_controller_corrects_before_output_and_capture():
    from igris_object_qp.controller import ObjectTeleopController
    from igris_object_qp.tow3_adapter import Tow3ObjectCommandAdapter
    from igris_pyroki.object_live import LiveObjectController
    from test_end_to_end_cpu import _sample
    limits=CoreArmLimits()
    qp=LiveObjectController(joint_limits=limits,downstream_managed_motion=True)
    controller=ObjectTeleopController(qp,initially_enabled=True)
    adapter=Tow3ObjectCommandAdapter()
    raw=qp.default.copy();raw[20:22]=(.692658,-.398243)
    command=adapter.consume(_sample(1,raw,10.),now=10.)
    out=controller.update(command,now=10.,dt=.02)
    assert out.mode=='TOW3' and out.accepted
    assert out.qp_state['tow3_wrist_projection']['applied']
    limits.validate(out.q);limits.validate(qp.q)
    np.testing.assert_array_equal(out.q, out.qp_state['q'])
