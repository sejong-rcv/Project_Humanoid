import numpy as np
from igris_object_qp.integrated_handover import IntegratedHandover
from igris_object_qp.phased_tracking import PhasedContinuousHandover


class QP:
    mode = 'TOW3'
    alignment_progress = 0.
    contact_errors = np.zeros(2)
    alignment_rotation_errors = np.zeros(2)
    rejected = False
    def update(self, command, now, dt):
        if command.mode_request == 'OBJECT': self.mode = 'QP'
        q = self.q.copy(); q[15] += .001
        return dict(q=q, accepted=not self.rejected, mode=self.mode, reason='test rejection')


def make():
    return PhasedContinuousHandover(np.zeros(31), QP(), np.zeros(31))


def test_entry_and_ready_remain_exactly_legacy():
    p=make(); legacy=IntegratedHandover(np.zeros(31), QP(), np.zeros(31))
    p.enable(); legacy.enable()
    raw=np.zeros(31);raw[15]=.3
    for k in range(100):
        q,_=legacy.step(raw,fresh=True)
        samples,_=p.samples(raw,fresh=True)
        assert not p.continuous
        np.testing.assert_allclose(samples[-1],q)
    p.action('ready')
    legacy.q=p.q.copy();legacy.action('ready')
    for k in range(200):
        q,_=legacy.step(raw,fresh=True)
        samples,_=p.samples(raw,fresh=True)
        assert not p.continuous
        np.testing.assert_allclose(samples[-1],q)


def test_qp_gate_pause_gap_arm_hold_and_rejection():
    p=make();p.enable();p.action('qp')
    raw=np.zeros(31)
    for k in range(150):
        p.samples(raw,fresh=True)
        assert not p.continuous  # Time alone cannot enable it.
    p.qp.alignment_progress=1.
    for k in range(5):p.samples(raw,fresh=True)
    assert p.continuous
    for reason in ('pause','gap','arm_hold'):
        held=p.q.copy()
        if reason=='pause':p.pause()
        if reason=='arm_hold':p.action('arm_hold')
        samples,_=p.samples(raw,fresh=reason!='gap')
        assert not p.continuous
        np.testing.assert_array_equal(samples[-1][15:29],held[15:29])
        p.enable();p.arm_hold=False
        for k in range(110):p.samples(raw,fresh=True)
    p.qp.rejected=True
    samples,status=p.samples(raw,fresh=True)
    assert status.startswith('QP_REJECTED_TO_TOW3')
    assert not p.continuous


def test_projection_acknowledgement_uses_applied_not_requested_pose():
    p=make();p.enable();p.action('qp')
    p.q[15]=.5
    applied=np.zeros(31);applied[15]=.1
    p.acknowledge(applied)
    assert p.pending and p.reanchor and not p.continuous
    np.testing.assert_array_equal(p.q,applied)
    np.testing.assert_array_equal(p.tracker.q,applied)
