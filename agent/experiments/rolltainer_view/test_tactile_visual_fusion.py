import importlib.util
from pathlib import Path
import unittest


class FusionTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name('tactile_visual_fusion.py')
        self.assertTrue(path.exists(), 'Tactile / visual fusion not implemented')
        spec = importlib.util.spec_from_file_location('tactile_visual_fusion', path)
        self.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.m)

    def candidate(self, box=8, gaps=(2., 2.), hands=(1, 2), fresh=True):
        return dict(id=box, hands=list(hands), gaps=list(gaps), fresh=fresh,
                    between=max(gaps) <= 10, width=200., rank=.9)

    def tactile(self, energy=.16, valid=True, state='ON'):
        return {side:dict(clipped_energy=energy, valid=valid, state=state) for side in ['left', 'right']}

    def arm(self):
        observer = self.m.FusionObserver()
        for i in range(8):
            result = observer.step(i * .1, [self.candidate()], self.tactile())
        self.assertEqual(result['state'], 'GRASPED_CANDIDATE')
        return observer

    def test_relative_drop_with_visual_separation_releases_above_absolute_off_floor(self):
        observer = self.arm()
        results = [observer.step(.8 + i * .1, [self.candidate(gaps=(24, 28))],
                                self.tactile(.05, state='UNCERTAIN')) for i in range(6)]
        events = [r for r in results if r['event']]
        self.assertEqual([r['event'] for r in events], ['FUSED_RELEASE_CANDIDATE'])
        self.assertGreater(events[0]['confirmed_at_s'], events[0]['drop_since_s'])
        self.assertFalse(events[0]['task_done'])

    def test_pressure_drop_without_hand_separation_is_not_release(self):
        observer = self.arm()
        for i in range(8):
            result = observer.step(.8 + i * .1, [self.candidate()], self.tactile(.025))
            self.assertNotEqual(result['event'], 'FUSED_RELEASE_CANDIDATE')
        self.assertEqual(result['state'], 'RELEASE_PENDING_VISUAL')

    def test_visual_separation_without_pressure_drop_is_not_release(self):
        observer = self.arm()
        for i in range(8):
            result = observer.step(.8 + i * .1, [self.candidate(gaps=(30, 30))], self.tactile())
            self.assertNotEqual(result['event'], 'FUSED_RELEASE_CANDIDATE')
        self.assertEqual(result['state'], 'RELEASE_PENDING_TACTILE')

    def test_other_box_or_other_hands_cannot_confirm_remembered_release(self):
        for wrong in [self.candidate(box=9, gaps=(30, 30)), self.candidate(hands=(1, 3), gaps=(30, 30))]:
            observer = self.arm()
            for i in range(6):
                result = observer.step(.8 + i * .1, [wrong], self.tactile(.025))
                self.assertNotEqual(result['event'], 'FUSED_RELEASE_CANDIDATE')
            self.assertEqual(result['state'], 'UNKNOWN_VISUAL')

    def test_invalid_tactile_or_stale_masks_cannot_release(self):
        observer = self.arm()
        for i in range(5):
            result = observer.step(.8 + i * .1, [self.candidate(gaps=(30, 30))], self.tactile(0, valid=False))
            self.assertIsNone(result['event'])
        observer = self.arm()
        for i in range(5):
            result = observer.step(.8 + i * .1, [self.candidate(gaps=(30, 30), fresh=False)], self.tactile(0))
            self.assertIsNone(result['event'])

    def test_one_hand_drop_is_partial_and_does_not_release(self):
        observer = self.arm(); tactile = self.tactile(); tactile['left']['clipped_energy'] = .02
        for i in range(6):
            result = observer.step(.8 + i * .1, [self.candidate(gaps=(30, 30))], tactile)
        self.assertEqual(result['state'], 'PARTIAL_RELEASE_CANDIDATE')
        self.assertIsNone(result['event'])

    def test_receive_time_join_uses_past_sensor_samples_only(self):
        rows = [{side:dict(receive_time_s=t + offset, clipped_energy=.1, state='ON')
                 for side, offset in [('left', 0), ('right', .01)]} for t in [1.03, 1.06, 1.09]]
        result = self.m.align_tactile(rows, 1.08)
        self.assertEqual(result['left']['sample_index'], 1)
        self.assertEqual(result['right']['sample_index'], 1)
        self.assertTrue(result['left']['valid'])
        self.assertFalse(self.m.align_tactile(rows, 1.01)['left']['valid'])
        self.assertFalse(self.m.align_tactile(rows, 1.30)['right']['valid'])

    def test_lost_target_timeout_cannot_reuse_old_grasp_reference(self):
        observer = self.arm()
        for i in range(15):
            result = observer.step(.8 + i * .1, [], self.tactile(.02))
        self.assertIsNone(result['target_id'])
        result = observer.step(2.3, [self.candidate(gaps=(30, 30))], self.tactile(.02))
        self.assertIsNone(result['event'])


if __name__ == '__main__':
    unittest.main()
