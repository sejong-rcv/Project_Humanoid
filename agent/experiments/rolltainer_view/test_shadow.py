"""Behavior checks for advisory temporal evidence, not physical success."""
import unittest
from shadow import TemporalMonitor


def obs(t, *, x=.35, clearance=(.08,.08), valid=True):
    return {'t':t, 'valid':valid, 'reason':'missing depth' if not valid else '',
            'center_m':[x,0,.89], 'bottom_gap_m':0., 'clearance_m':list(clearance)}


class MonitorTests(unittest.TestCase):
    def test_success_requires_continuous_evidence(self):
        m=TemporalMonitor()
        self.assertFalse(m.update(obs(0))['visual_completion_candidate'])
        for i in range(1,21):
            out=m.update(obs(i/10))
        self.assertTrue(out['visual_completion_candidate'])
        self.assertFalse(out['task_done'])

    def test_one_hand_remaining_never_completes(self):
        m=TemporalMonitor()
        for i in range(30):
            out=m.update(obs(i/10,clearance=(0.,.1)))
            self.assertFalse(out['visual_completion_candidate'])

    def test_missing_frame_revokes_and_restarts_dwell(self):
        m=TemporalMonitor()
        for i in range(20):
            m.update(obs(i/10))
        out=m.update(obs(2.,valid=False))
        self.assertEqual(out['decision'],'UNCERTAIN')
        self.assertFalse(out['visual_completion_candidate'])
        self.assertFalse(m.update(obs(2.1))['visual_completion_candidate'])

    def test_motion_after_placement_stays_flagged(self):
        m=TemporalMonitor()
        for i in range(10):
            m.update(obs(i/10,clearance=(0.,0.)))
        for i in range(10,30):
            out=m.update(obs(i/10,x=.39))
            self.assertFalse(out['visual_completion_candidate'])
        self.assertEqual(out['decision'],'PLACEMENT_MOVED')

    def test_timestamp_gap_cannot_count_as_observed_dwell(self):
        m=TemporalMonitor()
        m.update(obs(0))
        self.assertFalse(m.update(obs(20))['visual_completion_candidate'])
        self.assertEqual(m.update(obs(19))['decision'],'UNCERTAIN')


if __name__=='__main__':
    unittest.main()
