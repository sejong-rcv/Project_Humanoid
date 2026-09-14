import unittest
import numpy as np
import pallet_stability as m


class StabilityTests(unittest.TestCase):
    def bank(self,offset=0.,reference=210,visible=None):
        return dict(reference_id=reference,xy=(np.array([[0.,0.],[100.,0.],[0.,100.],[100.,100.]])+offset).tolist(),
                    usable=[True]*4 if visible is None else visible)

    def test_static_background_is_valid_and_small_jitter_is_stable(self):
        tracker=m.BackgroundStability()
        self.assertFalse(tracker.step(0,self.bank())['valid'])
        result=tracker.step(.1,self.bank(.5))
        self.assertTrue(result['valid']);self.assertTrue(result['stable'])
        self.assertEqual(result['common_points'],4)

    def test_cumulative_drift_is_not_stability_even_with_small_steps(self):
        tracker=m.BackgroundStability()
        for i in range(6): result=tracker.step(i/10,self.bank(i*2))
        self.assertFalse(result['stable'])
        self.assertGreater(result['window_excursion_px'],8)

    def test_track_loss_and_reference_switch_are_not_stationary(self):
        for bank in [None,self.bank(visible=[True,True,False,False]),self.bank(reference=999)]:
            tracker=m.BackgroundStability();tracker.step(0,self.bank())
            self.assertFalse(tracker.step(.1,bank)['valid'])

    def test_time_gap_and_nan_do_not_look_stable(self):
        tracker=m.BackgroundStability();tracker.step(0,self.bank())
        self.assertFalse(tracker.step(.5,self.bank())['valid'])
        bank=self.bank();bank['xy'][0]=[float('nan'),0];bank['xy'][1]=[float('nan'),0]
        self.assertFalse(tracker.step(.6,bank)['valid'])

    def test_same_recording_join_rejects_other_dataset_or_timestamp(self):
        fusion=dict(dataset='new',revision='abc',frames=[dict(frame=0,image_receive_time_s=1.)])
        zone=dict(dataset='old',revision='abc',frames=[])
        with self.assertRaises(ValueError): m.join_zone_evidence(fusion,zone)
        zone.update(dataset='new',frames=[dict(frame=0,image_receive_time_s=2.)])
        with self.assertRaises(ValueError): m.join_zone_evidence(fusion,zone)
        zone['frames'][0]['image_receive_time_s']=1.
        self.assertIn(0,m.join_zone_evidence(fusion,zone))


if __name__=='__main__': unittest.main()
