import numpy as np
from igris_object_qp.workflow import Workflow
from igris_object_qp.ready_table import trajectory
from igris_object_qp.core_limits import CoreArmLimits
from igris_pyroki.object_live import LiveObjectController


def test_real_qp_ready_handover_capture_hold_resume():
    qp=LiveObjectController(object_input_mode='ee_center',joint_limits=CoreArmLimits(),downstream_managed_motion=True)
    # Compatible synthetic fixture only; NOT an approved replacement ready skill.
    f=Workflow(qp,dict(samples=trajectory(20,roll_deg=60,elbow_deg=114)))
    f.action('ready')
    for _ in range(161):f.tick(None,fresh=False,dt=.05)
    assert f.state=='READY'
    q=f.q.copy();source=np.zeros(31)
    f.action('a',source);f.tick(source,fresh=True,dt=.01,now=10.)
    assert f.state=='TOW3'
    np.testing.assert_allclose(q[15:29],f.q[15:29],atol=1e-6)
    f.action('object',source);f.tick(source,fresh=True,dt=.01,now=10.01)
    assert f.state=='QP',f.reason
    width=qp.width;pose=qp.object_pose.copy()
    f.action('b',source);held=f.q.copy()
    f.tick(source+1,fresh=True,waist_axis=1,width_axis=-1,dt=.05,now=10.06)
    np.testing.assert_allclose(f.q[15:29],held[15:29])
    assert qp.width==width and f.q[0]>held[0]
    f.action('b',source+1)
    assert f.state=='QP' and qp.width==width
    np.testing.assert_allclose(qp.object_pose,pose)
    # Rebase maps the changed operator posture exactly onto the held joint target.
    np.testing.assert_allclose(f._input(source+1)[15:29],held[15:29])
    # A receive gap holds the whole output, but is not a latched user pause.
    before=f.q.copy();width=qp.width;pose=qp.object_pose.copy()
    f.tick(None,fresh=False,dt=.01,now=11.)
    assert f.state=='INPUT_HOLD'
    f.tick(source+2,fresh=True,width_axis=-1,waist_axis=1,dt=.01,now=12.)
    assert f.state=='QP'
    np.testing.assert_array_equal(f.q,before)
    np.testing.assert_array_equal(qp.object_pose,pose)
    assert qp.width==width
    np.testing.assert_allclose(f._input(source+2)[15:29],before[15:29])


def test_original_120_degree_ready_rejected_without_motion_or_clipping():
    qp=LiveObjectController(object_input_mode='ee_center',joint_limits=CoreArmLimits(),downstream_managed_motion=True)
    f=Workflow(qp,dict(samples=trajectory(20,roll_deg=60,elbow_deg=120)))
    assert f.ready_error is not None
    f.action('ready');f.tick(None,fresh=False,dt=.05)
    assert f.state=='HOME' and np.all(f.q==0)
    assert 'READY rejected' in f.reason
