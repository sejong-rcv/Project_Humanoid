import unittest
import numpy as np
from zone_dense_points import sample_points, usable_points


class DensePointsTests(unittest.TestCase):
    def test_all_seventy_points_cover_the_whole_frame_outside_segmentation(self):
        image=np.full((480,640,3),120,np.uint8)
        excluded=np.zeros((480,640),bool); excluded[180:320,240:400]=True
        xy=sample_points(image,excluded)
        self.assertEqual(len(xy),70)
        pixels=np.rint(xy).astype(int)
        self.assertFalse(excluded[pixels[:,1],pixels[:,0]].any())
        self.assertLess(xy[:,0].min(),60); self.assertGreater(xy[:,0].max(),580)
        self.assertLess(xy[:,1].min(),50); self.assertGreater(xy[:,1].max(),430)
        # More than half must not be confined to the old central crop.
        self.assertGreater(int(((xy[:,0]<180)|(xy[:,0]>=500)|(xy[:,1]<60)|(xy[:,1]>=380)).sum()),35)

    def test_exact_mask_without_dilation_or_central_crop(self):
        excluded=np.zeros((480,640),bool); excluded[100,100]=True
        xy=np.array([[100,100],[101,100],[20,20],[620,450],[-1,10],[640,0]],float)
        self.assertEqual(usable_points(xy,np.ones(6,bool),excluded).tolist(),[False,True,True,True,False,False])


if __name__=='__main__':
    unittest.main()
