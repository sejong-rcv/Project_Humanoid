import importlib.util
from pathlib import Path
import unittest
import numpy as np


class TactileTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name('tactile_contact.py')
        self.assertTrue(path.exists(), 'Tactile observer not implemented')
        spec = importlib.util.spec_from_file_location('tactile_contact', path)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)
        self.calibration = np.zeros((120, 384))

    def observer(self):
        return self.m.ContactObserver(self.m.calibrate(self.calibration))

    def test_one_saturated_channel_and_one_frame_burst_are_not_contact(self):
        observer = self.observer()
        for i in range(50):
            x = np.zeros(384); x[0] = 1
            if i == 25:
                x[:] = 1
            result = observer.step(x, i / 30)
            self.assertNotEqual(result['state'], 'ON')
        self.assertEqual(result['state'], 'OFF')

    def test_sustained_contact_and_separation_have_distinct_onset_confirmation(self):
        observer = self.observer()
        results = []
        for i in range(60):
            x = np.zeros(384)
            if 15 <= i < 35:
                x[:160] = .8
            results.append(observer.step(x, i / 30))
        events = [(i, r) for i, r in enumerate(results) if r['event']]
        self.assertEqual([r['event'] for i, r in events], ['CONTACT_OFF', 'CONTACT_ON', 'CONTACT_OFF'])
        self.assertGreater(events[1][0], 15)
        self.assertGreater(events[2][0], 35)
        self.assertLess(events[1][1]['candidate_since_s'], events[1][1]['confirmed_at_s'])
        self.assertEqual(results[-1]['state'], 'OFF')

    def test_partial_signal_is_uncertain_not_silent_release(self):
        observer = self.observer()
        for i in range(15):
            x = np.zeros(384); x[:160] = .8
            observer.step(x, i / 30)
        for i in range(15, 45):
            x = np.zeros(384); x[:60] = .8
            result = observer.step(x, i / 30)
            self.assertNotEqual(result['event'], 'CONTACT_OFF')
        self.assertEqual(result['state'], 'UNCERTAIN')

    def test_missing_or_stale_data_is_not_separation(self):
        observer = self.observer()
        for i in range(15):
            observer.step(np.ones(384), i / 30)
        for t in [.5, .5, .8]:
            result = observer.step(np.full(384, np.nan), t)
            self.assertEqual(result['state'], 'UNKNOWN')
            self.assertIsNone(result['event'])

    def test_baseline_offset_and_fixed_saturated_channels_are_removed(self):
        baseline = np.full((120, 384), .15); baseline[:, :8] = 1
        calibration = self.m.calibrate(baseline)
        self.assertEqual(sum(calibration['usable_channels']), 376)
        observer = self.m.ContactObserver(calibration)
        for i in range(20):
            result = observer.step(baseline[0], i / 30)
        self.assertEqual(result['state'], 'OFF')

    def test_bilateral_release_requires_prior_bilateral_contact(self):
        observer = self.m.BilateralObserver()
        self.assertIsNone(observer.step('OFF', 'OFF')['event'])
        self.assertEqual(observer.step('ON', 'ON')['event'], 'BILATERAL_CONTACT_CANDIDATE')
        self.assertEqual(observer.step('OFF', 'ON')['state'], 'PARTIAL_SEPARATION')
        self.assertIsNone(observer.step('OFF', 'UNKNOWN')['event'])
        self.assertEqual(observer.step('OFF', 'OFF')['event'], 'BILATERAL_RELEASE_CANDIDATE')
        self.assertIsNone(observer.step('OFF', 'OFF')['event'])

    def test_freshness_gap_with_valid_low_values_does_not_instantly_release(self):
        observer = self.observer()
        for i in range(15):
            observer.step(np.ones(384), i / 30)
        result = observer.step(np.zeros(384), 1.0)
        self.assertEqual(result['state'], 'UNKNOWN')
        self.assertIsNone(result['event'])
        result = observer.step(np.zeros(384), 1.0)
        self.assertEqual(result['state'], 'UNKNOWN')


if __name__ == '__main__':
    unittest.main()
