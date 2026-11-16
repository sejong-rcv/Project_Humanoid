from dataclasses import replace
import numpy as np
from igris_pyroki.object_live import LiveObjectController
from igris_pyroki.object_command import ObjectOperatorCommand
from igris_object_qp.controller import ObjectTeleopController
from igris_object_qp.tow3_adapter import AdaptedTow3Command


def test_arm_hold_waist_global_pause_and_release_blend():
    qp=LiveObjectController(object_input_mode='ee_center')
    ctrl=ObjectTeleopController(qp,initially_enabled=True)
    q=qp.default.copy()
    a=AdaptedTow3Command(ObjectOperatorCommand(q,True),1,10.,False,1.)
    initial=ctrl.update(a,now=10.,dt=.02)
    held=ctrl.update(replace(a,arm_hold_toggle=True),now=10.02,dt=.02)
    assert held.mode=='ARM_HOLD'
    np.testing.assert_array_equal(held.q[15:29],initial.q[15:29])
    assert abs(held.q[0]-initial.q[0]-.008)<1e-10
    changed=q.copy();changed[15]+=.3
    a=replace(a,command=ObjectOperatorCommand(changed,True,mode_request='OBJECT',width_axis=-1.))
    still=ctrl.update(a,now=10.04,dt=.02)
    assert qp.mode=='TOW3' and still.width_m==held.width_m
    np.testing.assert_array_equal(still.q[15:29],held.q[15:29])
    paused=ctrl.update(replace(a,enable_toggle=True),now=10.06,dt=.02)
    assert paused.mode=='PAUSED'
    np.testing.assert_array_equal(paused.q,still.q)
    ctrl.update(replace(a,enable_toggle=True),now=10.08,dt=.02)
    released=ctrl.update(replace(a,command=ObjectOperatorCommand(changed,True),arm_hold_toggle=True),now=10.10,dt=.02)
    assert released.mode=='TOW3' and 'transition' in released.reason
    assert abs(released.q[15]-held.q[15])<.001
