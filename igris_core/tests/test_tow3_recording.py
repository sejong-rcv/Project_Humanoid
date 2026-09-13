import json
import tempfile
import unittest
from pathlib import Path
from igris_core.tow3_recording import Tow3Recorder


def frame(b=False, **side):
    return {'type': 'telemetry', 't': 12.0,
            'controllerProc': {'connected': True, 'sides': [
                {'online': True, 'fault': False, 'sw2': False},
                {'online': True, 'fault': False, 'sw2': b, **side}]},
            'dxl': {'fresh': True, 'valid': True, 'id': list(range(14)),
                    'jointCmd': [0.2]*14, 'position': [0.1]*14,
                    'velocity': [0.0]*14}, 'robot': {'valid': False}}


class Tow3Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rec = Tow3Recorder(Path(self.tmp.name), 'ws://test')
        self.addCleanup(self.rec.stop, 'test_cleanup')

    def feed(self, b, t, **side):
        self.rec.consume(frame(b, **side), now_ns=int(t*1e9))

    def test_two_presses_save_raw_and_csv_without_hold_retrigger(self):
        self.feed(False, 1)
        self.feed(True, 2)
        self.feed(True, 3)
        self.feed(False, 4)
        self.assertTrue(self.rec.recording)
        self.feed(True, 5)
        self.assertFalse(self.rec.recording)
        episodes = list(Path(self.tmp.name).glob('episode_*'))
        self.assertEqual(len(episodes), 1)
        rows = [json.loads(x) for x in (episodes[0]/'raw.jsonl').read_text().splitlines()]
        samples = [x for x in rows if x['record_type']=='tow3_telemetry']
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0]['telemetry']['dxl']['jointCmd'], [0.2]*14)
        summary = json.loads((episodes[0]/'summary.json').read_text())
        self.assertEqual(summary['samples'], 4)
        self.assertEqual(summary['robot_valid_samples'], 0)
        self.assertEqual(summary['reason'], 'right_b')
        self.assertEqual(len((episodes[0]/'joints.csv').read_text().splitlines()), 5)
        self.feed(False, 6)
        self.feed(True, 7)
        self.rec.stop('shutdown')
        self.assertEqual(len(list(Path(self.tmp.name).glob('episode_*'))), 2)

    def test_initial_held_and_bounce_do_not_toggle(self):
        self.feed(True, 1)
        self.assertFalse(self.rec.recording)
        self.feed(False, 2)
        self.feed(True, 3)
        self.feed(False, 3.01)
        self.feed(True, 3.02)
        self.assertTrue(self.rec.recording)

    def test_invalid_controller_cannot_create_edge(self):
        self.feed(False, 1)
        self.feed(True, 2, online=False)
        self.feed(True, 3)
        self.assertFalse(self.rec.recording)
        self.feed(False, 4)
        self.feed(True, 5)
        self.assertTrue(self.rec.recording)

    def test_disconnect_closes_and_requires_fresh_release(self):
        self.feed(False, 1)
        self.feed(True, 2)
        self.rec.disconnected()
        self.assertFalse(self.rec.recording)
        self.feed(True, 3)
        self.assertFalse(self.rec.recording)
        self.assertEqual(self.rec.last_summary['reason'], 'connection_lost')

    def test_long_telemetry_gap_cannot_toggle_from_old_release(self):
        self.feed(False, 1)
        self.feed(True, 20)
        self.assertFalse(self.rec.recording)


if __name__ == '__main__':
    unittest.main()
