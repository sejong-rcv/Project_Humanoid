import importlib.util
from pathlib import Path
import unittest

import numpy as np


class BackgroundMotionTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('background_motion.py');self.assertTrue(path.exists())
        spec=importlib.util.spec_from_file_location('background_motion',path)
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)

    def bank(self,xy,usable=None,ref=1,zone='PALLET'):
        return dict(zone=zone,reference_id=ref,xy=np.asarray(xy,float).tolist(),usable=usable or [True]*len(xy))

    def test_opposite_vectors_do_not_cancel_magnitude_motion(self):
        o=self.m.BackgroundMotion();base=[[i*10,0] for i in range(6)];o.step(0,[self.bank(base)])
        moved=[[x+(3 if i%2 else -3),y] for i,(x,y) in enumerate(base)]
        r=o.step(.1,[self.bank(moved)]);self.assertTrue(r['non_static']);self.assertAlmostEqual(r['median_speed_px_s'],30)

    def test_static_jitter_and_support_threshold(self):
        for n,valid in [(5,False),(6,True)]:
            o=self.m.BackgroundMotion();base=[[i,0] for i in range(n)];o.step(0,[self.bank(base)])
            r=o.step(.1,[self.bank([[x+.1,y] for x,y in base])]);self.assertEqual(r['valid'],valid)
            if valid:self.assertFalse(r['non_static'])

    def test_gap_and_reference_change_are_unavailable(self):
        base=[[i,0] for i in range(6)]
        for change in ['gap','reference']:
            o=self.m.BackgroundMotion();o.step(0,[self.bank(base)])
            r=o.step(.3 if change=='gap' else .1,[self.bank(base,ref=2 if change=='reference' else 1)])
            self.assertFalse(r['valid']);self.assertIsNone(r['non_static'])
            ref=2 if change=='reference' else 1
            r=o.step((.4 if change=='gap' else .2),[self.bank([[x+3,y] for x,y in base],ref=ref)])
            self.assertTrue(r['valid'])

    def test_supported_bank_selected_by_common_count_not_speed(self):
        o=self.m.BackgroundMotion();slow=[[i,0] for i in range(7)];fast=[[i,10] for i in range(6)]
        o.step(0,[self.bank(slow,zone='PALLET'),self.bank(fast,ref=2,zone='ROLLTAINER')])
        r=o.step(.1,[self.bank([[x+1,y] for x,y in slow],zone='PALLET'),self.bank([[x+10,y] for x,y in fast],ref=2,zone='ROLLTAINER')])
        self.assertEqual(r['zone'],'PALLET');self.assertFalse(r['non_static'])


if __name__=='__main__':unittest.main()
