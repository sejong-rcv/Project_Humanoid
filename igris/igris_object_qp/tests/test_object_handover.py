import numpy as np
from igris_object_qp.object_handover import ObjectHandover


class FakeQP:
    mode='TOW3'
    rejected=False
    def update(self, command, now, dt):
        if command.mode_request=='OBJECT':self.mode='QP'
        q=self.q.copy();q[15]=.3
        return dict(q=q,mode=self.mode,accepted=not self.rejected,reason='fixture reject')


def test_entry_return_reject_and_nonowned_hold():
    initial=np.zeros(31);initial[0]=.2
    qp=FakeQP();h=ObjectHandover(initial,qp)
    assert not h.request('QP')
    h.enable();assert h.request('QP')
    raw=np.zeros(31)
    q,_=h.step(raw,fresh=True)
    np.testing.assert_array_equal(q,initial)
    for i in range(150):
        before=q.copy();q,_=h.step(raw,fresh=True,now=i*.02)
        assert np.max(abs(q-before))<=.5*.02/1.875+1e-12
        assert q[0]==.2
    qp.rejected=True
    before=q.copy();q,status=h.step(raw,fresh=True)
    assert h.mode=='TOW3' and status.startswith('QP_REJECTED_TO_TOW3')
    np.testing.assert_array_equal(q,before)


def test_pause_and_gap_reentry_start_at_held_target():
    h=ObjectHandover(np.zeros(31),FakeQP());h.enable();h.request('QP')
    raw=np.zeros(31)
    for _ in range(80):h.step(raw,fresh=True)
    held=h.q.copy();h.pause()
    np.testing.assert_array_equal(h.step(raw+.1,fresh=True)[0],held)
    h.enable()
    np.testing.assert_array_equal(h.step(raw+.1,fresh=True)[0],held)
    h.step(None,fresh=False)
    np.testing.assert_array_equal(h.step(raw,fresh=True)[0],held)


def test_real_solver_entry_from_synthetic_ready():
    from igris_pyroki.object_live import LiveObjectController
    from igris_object_qp.core_limits import CoreArmLimits
    from igris_object_qp.ready_table import trajectory
    initial=np.asarray(trajectory(20,roll_deg=60,elbow_deg=114)[-1]['q31'])
    qp=LiveObjectController(joint_limits=CoreArmLimits(),
        downstream_managed_motion=True,object_input_mode='ee_center',elbow_clearance=True)
    qp.elbow_clearance.mode='spread';qp.elbow_clearance.spread_deg=20.
    h=ObjectHandover(initial,qp);h.enable();h.request('QP')
    q,status=h.step(initial,fresh=True,now=10.)
    assert h.mode=='QP',h.reason
    np.testing.assert_array_equal(q,initial)
    for i in range(10):
        q,status=h.step(initial,fresh=True,now=10.+(i+1)*.02)
        assert h.mode=='QP',h.reason
        h.limits.validate(q)
    h.request('TOW3')
    np.testing.assert_array_equal(h.step(initial,fresh=True)[0],q)
