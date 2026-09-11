import importlib.util
from pathlib import Path
import unittest
import numpy as np


class YawTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('yaw_transport.py')
        self.assertTrue(path.exists(),'Yaw-specific background observer not implemented')
        spec=importlib.util.spec_from_file_location('yaw_transport',path)
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)

    def bank(self,dx=0,dy=0,reference=210,visible=None):
        xy=np.array([[50.,50.],[250.,50.],[50.,250.],[250.,250.]])+[dx,dy]
        return dict(zone='PALLET',reference_id=reference,xy=xy.tolist(),
                    inlier_ids=list(range(4)) if visible is None else visible,
                    quality=dict(accepted=True,count=4))

    def test_large_coherent_horizontal_motion_is_yaw_candidate(self):
        observer=self.m.YawMotion()
        observer.step(0,[self.bank()])
        r=observer.step(.1,[self.bank(dx=8)])
        self.assertTrue(r['valid']);self.assertTrue(r['large_horizontal'])
        self.assertAlmostEqual(r['horizontal_speed_px_s'],80)

    def test_vertical_lift_or_small_jitter_is_not_transport(self):
        for dx,dy in [(0,12),(2,0),(8,10)]:
            observer=self.m.YawMotion();observer.step(0,[self.bank()])
            self.assertFalse(observer.step(.1,[self.bank(dx,dy)])['large_horizontal'])

    def test_opposite_point_directions_are_not_coherent_yaw(self):
        observer=self.m.YawMotion();observer.step(0,[self.bank()])
        bank=self.bank();bank['xy'][0][0]+=10;bank['xy'][1][0]+=10
        bank['xy'][2][0]-=10;bank['xy'][3][0]-=10
        self.assertFalse(observer.step(.1,[bank])['large_horizontal'])

    def test_reference_switch_loss_or_time_gap_cannot_prove_motion(self):
        for t,bank in [(.1,self.bank(dx=20,reference=999)),(.1,self.bank(dx=20,visible=[0,1])),(.5,self.bank(dx=20))]:
            observer=self.m.YawMotion();observer.step(0,[self.bank()])
            self.assertFalse(observer.step(t,[bank])['valid'])

    def test_speed_is_time_normalized(self):
        for dt,dx in [(.1,8),(.2,16)]:
            observer=self.m.YawMotion();observer.step(0,[self.bank()])
            r=observer.step(dt,[self.bank(dx)])
            self.assertAlmostEqual(r['horizontal_speed_px_s'],80)

    def test_destination_requires_rolltainer_support_not_just_still_points(self):
        points=[[float(x),float(y)] for y in [50,150,250] for x in [50,150,250,350]]
        bank=dict(zone='PALLET',reference_id=510,xy=points,inlier_ids=list(range(12)),
                  quality=dict(accepted=True,count=12))
        observer=self.m.DestinationTracking()
        observer.step(0,[bank]);self.assertFalse(observer.step(.1,[bank])['valid'])
        bank['zone']='ROLLTAINER';bank['quality']['count']=8;bank['inlier_ids']=list(range(8))
        self.assertFalse(observer.step(.2,[bank])['valid'])
        bank['quality']['count']=12;bank['inlier_ids']=list(range(12))
        observer.step(.3,[bank]);result=observer.step(.4,[bank])
        self.assertTrue(result['valid']);self.assertTrue(result['stable'])
        self.assertFalse(observer.step(.5,[])['valid'])


if __name__=='__main__':unittest.main()
