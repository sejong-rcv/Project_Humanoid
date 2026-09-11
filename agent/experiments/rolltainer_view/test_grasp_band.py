import unittest
import numpy as np
from grasp_band import facing_band, ReleaseObserver

class GraspTests(unittest.TestCase):
    def scene(self):
        hands=[]
        for x in (10,80):
            m=np.zeros((100,110),bool); m[15:85,x:x+15]=True; hands.append(m)
        box=np.zeros_like(hands[0]); box[15:46,25:80]=True
        support=np.zeros_like(box); support[78:98,25:80]=True
        return hands,box,support

    def test_high_box_passes_but_small_lower_support_overlap_does_not(self):
        hands,box,support=self.scene()
        self.assertTrue(facing_band(*hands,box)['between'])
        self.assertFalse(facing_band(*hands,support)['between'])

    def test_rotation_and_hand_order_do_not_change_result(self):
        hands,box,_=self.scene()
        self.assertTrue(facing_band(np.rot90(hands[1]),np.rot90(hands[0]),np.rot90(box))['between'])

    def test_missing_hand_is_unknown(self):
        hands,box,_=self.scene()
        self.assertFalse(facing_band(hands[0],np.zeros_like(box),box)['between'])

    def test_missing_or_wrong_target_cannot_emit_release(self):
        o=ReleaseObserver()
        o.step(3,True,[1,1],held_id=3)
        for _ in range(5): self.assertIsNone(o.step(3,False,[],held_id=None)['event'])
        for _ in range(5): self.assertIsNone(o.step(4,True,[30,30],held_id=None)['event'])

    def test_release_requires_both_hands_and_three_fresh_samples(self):
        o=ReleaseObserver(); o.step(3,True,[1,1],held_id=3)
        for _ in range(4): self.assertIsNone(o.step(3,True,[30,1],held_id=None)['event'])
        for _ in range(2): self.assertIsNone(o.step(3,True,[30,30],held_id=None)['event'])
        self.assertEqual(o.step(3,True,[30,30],held_id=None)['event'],'VISUAL_RELEASE_CANDIDATE')
        self.assertIsNone(o.step(3,True,[30,30],held_id=None)['event'])

if __name__=='__main__': unittest.main()
