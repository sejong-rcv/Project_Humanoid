"""Offline draft labeling contracts, independent of GPU perception."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

MODULE = Path(__file__).with_name('logistics_labels.py')


class DraftLabelTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.exists(), 'Destination-aware draft labeler is not implemented')
        spec = importlib.util.spec_from_file_location('logistics_labels', MODULE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def row(self, frame, zone='PALLET', held=8, distance=0, state='HELD_CANDIDATE', event=None, age=0):
        return dict(frame=frame, zone=zone, held_id=held, target_age=age,
                    relative_motion_px=distance,
                    release=dict(state=state, event=event, target=8))

    def test_transport_destination_does_not_follow_visible_zone(self):
        observer = self.m.DraftObserver('PALLET', 'ROLLTAINER')
        observer.step(self.row(0))
        for f in [3, 6, 9]:
            result = observer.step(self.row(f, distance=30))
        self.assertEqual(result['phase'], 'TRANSPORT')
        result = observer.step(self.row(12, zone='UNKNOWN', distance=None))
        self.assertEqual(result['label'], '롤테이너로 이송')
        self.assertEqual(result['destination_zone'], 'ROLLTAINER')
        self.assertEqual(result['review_status'], 'UNREVIEWED')
        self.assertFalse(result['training_eligible'])
        self.assertFalse(result['task_done'])

    def test_reverse_task_labels_pallet_destination(self):
        observer = self.m.DraftObserver('ROLLTAINER', 'PALLET')
        observer.step(self.row(0, zone='ROLLTAINER'))
        for f in [3, 6, 9]:
            result = observer.step(self.row(f, zone='ROLLTAINER', distance=30))
        self.assertEqual(result['label'], '팔레트로 이송')

    def test_missing_target_is_unknown_not_release_or_transport(self):
        observer = self.m.DraftObserver('PALLET', 'ROLLTAINER')
        observer.step(self.row(0))
        result = observer.step(self.row(3, held=None, state='UNKNOWN'))
        self.assertEqual(result['phase'], 'UNKNOWN')
        self.assertIsNone(result['event'])
        result = observer.step(self.row(6, age=1))
        self.assertEqual(result['phase'], 'UNKNOWN')

    def test_place_gate_needs_sustained_destination_and_transport(self):
        observer = self.m.DraftObserver('PALLET', 'ROLLTAINER')
        observer.step(self.row(0))
        for f in [3, 6, 9]:
            observer.step(self.row(f, distance=30))
        for f in [12, 15, 18, 21]:
            result = observer.step(self.row(f, zone='ROLLTAINER', distance=None))
            self.assertEqual(result['phase'], 'TRANSPORT')
        result = observer.step(self.row(24, zone='ROLLTAINER', distance=None))
        self.assertEqual(result['phase'], 'PLACE')
        self.assertIn('zone_only_place_proxy', result['review_reasons'])

    def test_release_does_not_establish_success_and_empty_return_is_not_transport(self):
        observer = self.m.DraftObserver('PALLET', 'ROLLTAINER')
        observer.step(self.row(0))
        result = observer.step(self.row(3, zone='ROLLTAINER', held=None,
                               state='SEPARATED', event='VISUAL_RELEASE_CANDIDATE'))
        self.assertEqual(result['phase'], 'RELEASE')
        self.assertEqual(result['release_zone_check'], 'DESTINATION_VIEW_ONLY')
        self.assertFalse(result['task_done'])
        result = observer.step(self.row(6, held=None, state='NO_ACTIVE_TARGET'))
        self.assertEqual(result['phase'], 'APPROACH')
        self.assertIsNone(result['held_id'])

    def test_camera_translation_is_not_box_motion(self):
        points = np.array([[0, 0], [100, 0], [0, 100], [100, 100], [50, 0], [0, 50], [100, 50], [50, 100]], float)
        bank = dict(xy=points.tolist(), inlier_ids=list(range(8)))
        shifted = dict(xy=(points + [10, 20]).tolist(), inlier_ids=list(range(8)))
        zero = self.m.relative_motion(bank, shifted, [50, 50], [60, 70])
        moving = self.m.relative_motion(bank, shifted, [50, 50], [60, 40])
        self.assertAlmostEqual(zero['distance_px'], 0, places=5)
        self.assertAlmostEqual(moving['distance_px'], 30, places=5)
        shifted['inlier_ids'] = [0, 1, 2]
        self.assertIsNone(self.m.relative_motion(bank, shifted, [50, 50], [60, 40])['distance_px'])

    def test_sparse_spans_do_not_cover_gaps_or_next_episode(self):
        rows = [self.row(1765, held=None, state='NO_ACTIVE_TARGET'),
                self.row(1768, held=None, state='NO_ACTIVE_TARGET'),
                self.row(1771)]
        report = self.m.label_samples(rows, episode_length=1771)
        self.assertEqual([f['frame'] for f in report['samples']], [1765, 1768])
        self.assertEqual(report['segments'][-1]['end_frame_exclusive'], 1771)
        self.assertEqual(report['unobserved_spans'], [[0, 1765]])
        report = self.m.label_samples([self.row(0), self.row(9)], episode_length=15)
        self.assertEqual(report['unobserved_spans'], [[3, 9], [12, 15]])
        self.assertEqual(len(report['segments']), 2)

    def test_four_spread_background_inliers_allow_motion_despite_one_outlier(self):
        points = np.array([[0, 0], [100, 0], [0, 100], [100, 100], [50, 50]], float)
        shifted = points + [10, 20]
        shifted[4] += [250, 200]
        anchor = dict(xy=points.tolist(), inlier_ids=list(range(5)))
        current = dict(xy=shifted.tolist(), inlier_ids=list(range(5)))
        motion = self.m.relative_motion(anchor, current, [50, 50], [60, 40])
        self.assertIsNotNone(motion['distance_px'])
        self.assertAlmostEqual(motion['distance_px'], 30, places=5)
        # Same count concentrated in a tiny patch is not sufficient support.
        anchor['xy'] = (points * .01).tolist()
        current['xy'] = (points * .01 + [10, 20]).tolist()
        self.assertIsNone(self.m.relative_motion(anchor, current, [50, 50], [60, 40])['distance_px'])

    def test_output_refuses_existing_directory_and_preserves_human_file(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'run'
            out.mkdir()
            human = out / 'user_events.jsonl'
            human.write_text('human label\n')
            with self.assertRaises(FileExistsError):
                self.m.create_output(out)
            self.assertEqual(human.read_text(), 'human label\n')


if __name__ == '__main__':
    unittest.main()
