import importlib.util
from pathlib import Path
import unittest


class TrackingPanelTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('tracking_panel.py')
        self.assertTrue(path.exists(),'Restored tracking panel not implemented')
        spec=importlib.util.spec_from_file_location('tracking_panel',path)
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)
        self.refs=[dict(zone='PALLET',frame=210,seed_xy=[[0,0]]*70),dict(zone='ROLLTAINER',frame=510,seed_xy=[[0,0]]*70)]

    def test_before_reference_is_not_tracking_failure(self):
        panels=self.m.tracking_summary(0,self.refs,[])
        self.assertEqual(panels['ROLLTAINER']['status'],'NOT_ENROLLED')
        self.assertEqual(panels['ROLLTAINER']['reference_seconds'],17.)
        self.assertEqual(panels['ROLLTAINER']['tracked'],0)

    def test_both_zone_banks_are_preserved_and_counts_distinguished(self):
        banks=[dict(zone=z,reference_id=f,xy=[[0,0]]*70,usable=[True]*12+[False]*58,inlier_ids=[0,1,2],quality=dict(count=3)) for z,f in [('PALLET',210),('ROLLTAINER',510)]]
        panels=self.m.tracking_summary(510,self.refs,banks)
        for z in ['PALLET','ROLLTAINER']:
            self.assertEqual(panels[z]['tracked'],70)
            self.assertEqual(panels[z]['visible'],12)
            self.assertEqual(panels[z]['inliers'],3)

    def test_missing_bank_after_enrollment_is_distinct_from_not_enrolled(self):
        panels=self.m.tracking_summary(600,self.refs,[])
        self.assertEqual(panels['ROLLTAINER']['status'],'TRACK_UNAVAILABLE')


if __name__=='__main__':unittest.main()
