import unittest
from candidate_review import camera_seeds, merge_seeds, unseen_intervals


class CandidateTests(unittest.TestCase):
    def test_camera_specific_threshold_keeps_low_range_peak(self):
        found = camera_seeds([0, .1, .2, .3, .4], [.35, .4, .5, .4, .35], .47,
                             smooth=1, distance=1, prominence=.06)
        self.assertEqual([p['t_s'] for p in found], [.2])

    def test_high_episode_start_is_not_lost(self):
        found = camera_seeds([0, .1, .2, .3], [.8, .7, .5, .3], .6,
                             smooth=1, distance=1, prominence=.06)
        self.assertEqual([p['t_s'] for p in found], [0])

    def test_flat_low_scores_do_not_force_a_candidate(self):
        self.assertEqual(camera_seeds([0, .1, .2], [.2, .2, .2], .6), [])

    def test_camera_union_merges_close_peaks_but_not_episodes(self):
        seeds = [{'episode':0, 't_s':3., 'camera':'left'},
                 {'episode':0, 't_s':4., 'camera':'right'},
                 {'episode':1, 't_s':3., 'camera':'head'}]
        groups = merge_seeds(seeds, {0:10., 1:4.})
        self.assertEqual(len(groups), 2)
        self.assertEqual((groups[0]['start_s'], groups[0]['end_s']), (.5, 5.5))
        self.assertEqual(len(groups[0]['triggers']), 2)
        self.assertEqual(groups[1]['end_s'], 4.)

    def test_unseen_complement_does_not_label_unselected_as_negative(self):
        self.assertEqual(unseen_intervals([(1.,3.), (2.,4.), (6.,8.)], 10.),
                         [(0.,1.),(4.,6.),(8.,10.)])


if __name__ == '__main__':
    unittest.main()
