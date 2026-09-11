"""Behavior checks for abstaining scene-reference matching."""
import unittest
import numpy as np
from zone_reference_probe import classify, verify_geometry, select_reference


class ZoneTests(unittest.TestCase):
    def test_tracking_accepts_three_consistent_spread_points_but_not_two(self):
        a=np.array([[210,90],[410,90],[210,270]],np.float32)
        self.assertTrue(verify_geometry(a,a+[12,8],min_inliers=3,min_ratio=.1)['accepted'])
        self.assertFalse(verify_geometry(a[:2],a[:2]+[12,8],min_inliers=3,min_ratio=.1)['accepted'])
        self.assertFalse(verify_geometry(a,a+[[0,0],[0,0],[100,20]],min_inliers=3,min_ratio=.1)['accepted'])
        self.assertFalse(verify_geometry(a*.01,a*.01+20,min_inliers=3,min_ratio=.1)['accepted'])

    def test_tracking_ratio_relaxes_without_relaxing_reference_defaults(self):
        a=np.array([[x,y] for y in (90,150,210,270,330) for x in (210,280,350,420)],np.float32)
        b=a+[12,8]
        b[8:]=np.random.default_rng(17).uniform([180,60],[500,380],(12,2))
        self.assertFalse(verify_geometry(a,b,min_inliers=3,min_ratio=.45)['accepted'])
        self.assertTrue(verify_geometry(a,b,min_inliers=3,min_ratio=.1)['accepted'])
        self.assertFalse(verify_geometry(a,b)['accepted'])

    def test_multiple_references_keep_strongest_valid_evidence(self):
        a=dict(accepted=True,count=20)
        b=dict(accepted=False,count=30)
        c=dict(accepted=True,count=11)
        self.assertEqual(select_reference([a,b,c]), a)

    def test_insufficient_and_ambiguous_evidence_abstains(self):
        # Removing the evidence floor or ambiguity margin would falsely label these.
        self.assertEqual(classify({'PALLET': 4, 'ROLLTAINER': 1}), 'UNKNOWN')
        self.assertEqual(classify({'PALLET': 20, 'ROLLTAINER': 18}), 'UNKNOWN')
        self.assertEqual(classify({'PALLET': 3, 'ROLLTAINER': 20}), 'ROLLTAINER')

    def test_well_spread_translation_passes(self):
        # Geometry must accept a genuine correspondence independent of zone names.
        xy = np.array([[x, y] for y in (90, 150, 210, 270) for x in (210, 280, 350, 420)], np.float32)
        self.assertTrue(verify_geometry(xy, xy+[12, 8])['accepted'])

    def test_clustered_or_scrambled_matches_fail(self):
        # Many matches on one tiny patch, or arbitrary matches, are not zone proof.
        xy = np.array([[x, y] for y in (90, 150, 210, 270) for x in (210, 280, 350, 420)], np.float32)
        self.assertFalse(verify_geometry(xy*.01+200, xy*.01+210)['accepted'])
        rng = np.random.default_rng(9)
        self.assertFalse(verify_geometry(xy, rng.uniform([180,60],[500,310], xy.shape))['accepted'])


if __name__ == '__main__':
    unittest.main()
