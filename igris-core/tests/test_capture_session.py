import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from igris_capture_control.capture_session import CaptureSession, read_packet, detect_board, target_for
from igris_capture_control.dds import URDF_NAMES


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.now = 10.
        self.s = CaptureSession(self.root, clock=lambda: self.now)
        b = cv2.aruco.CharucoBoard((5, 7), .025, .018,
                                 cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        im = cv2.copyMakeBorder(b.generateImage((500, 700)), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
        self.jpeg = cv2.imencode('.jpg', im)[1].tobytes()

    def tearDown(self):
        self.tmp.cleanup()

    def sample(self, *, speed=0., q=None):
        return dict(generated_unix_s=self.now, camera_received_unix_s=self.now,
                    low_received_unix_s=self.now, robot_received_unix_s=self.now,
                    camera_frames=int(self.now*100), low_samples=int(self.now*1000),
                    camera_source_seq=int(self.now*100), robot_state_code=0,
                    q=[0.]*31 if q is None else q, dq=[speed]*31)

    def settle(self):
        for _ in range(12):
            self.s.ingest(self.sample(), self.jpeg)
            self.now += .1

    def test_packet_is_one_atomic_metadata_image_record(self):
        p = self.root/'frame.packet'
        p.write_bytes(json.dumps(self.sample()).encode()+b'\n'+self.jpeg)
        meta, jpeg = read_packet(p)
        self.assertEqual(jpeg, self.jpeg)
        self.assertEqual(meta['q'], [0.]*31)

    def test_board_and_opencv_flat_corner_layout(self):
        result, annotated = detect_board(self.jpeg)
        self.assertEqual(result['corner_count'], 24)
        self.assertEqual(result['detector_preprocess'], 'raw')
        self.assertEqual(len(result['corners_px']), 24)
        self.assertGreater(len(annotated), 100)

    def test_board_detection_uses_contrast_fallback_only_when_it_improves_count(self):
        raw_corners = np.zeros((4, 1, 2), np.float32)
        raw_ids = np.arange(4, dtype=np.int32).reshape(-1, 1)
        enhanced_corners = np.zeros((8, 1, 2), np.float32)
        enhanced_ids = np.arange(8, dtype=np.int32).reshape(-1, 1)
        detector = unittest.mock.Mock()
        detector.detectBoard.side_effect = [
            (raw_corners, raw_ids, None, raw_ids),
            (enhanced_corners, enhanced_ids, None, enhanced_ids),
        ]
        with patch(
            'igris_capture_control.capture_session.cv2.aruco.CharucoDetector',
            return_value=detector,
        ):
            result, _ = detect_board(self.jpeg)
        self.assertEqual(result['corner_count'], 8)
        self.assertEqual(result['detector_preprocess'], 'clahe')

    def test_only_left_arm_and_neck_targets_change(self):
        current = np.arange(31, dtype=float)/100
        target = target_for(current, {n: -1. for n in URDF_NAMES})
        self.assertTrue(np.array_equal(target[:15], current[:15]))
        self.assertTrue(np.array_equal(target[22:29], current[22:29]))
        self.assertTrue(np.all(target[15:22] == -1))

    def test_moving_samples_cannot_be_saved(self):
        self.settle()
        self.s.ingest(self.sample(speed=.1), self.jpeg)
        with self.assertRaisesRegex(ValueError, '정지'):
            self.s.capture()

    def test_frozen_packet_does_not_accumulate_settling(self):
        m = self.sample()
        for _ in range(12):
            self.s.ingest(m, self.jpeg)
            self.now += .1
        with self.assertRaises(ValueError):
            self.s.capture()

    def test_future_and_stale_samples_rejected(self):
        self.settle()
        self.now += 2
        with self.assertRaisesRegex(ValueError, '수신'):
            self.s.capture()
        m = self.sample(); m['low_received_unix_s'] += 2
        self.s.ingest(m, self.jpeg)
        self.assertFalse(self.s.status()['can_capture'])

    def test_drifting_pose_cannot_settle_despite_zero_dq(self):
        for i in range(12):
            self.s.ingest(self.sample(q=[i*.002]*31), self.jpeg)
            self.now += .1
        self.assertFalse(self.s.status()['can_capture'])

    def test_save_is_raw_and_does_not_claim_candidate_arrival(self):
        self.settle()
        record = self.s.capture()
        saved = json.loads((self.root/record['id']/'metadata.json').read_text())
        self.assertFalse(saved['valid_for_calibration'])
        self.assertIsNone(saved['executed_candidate'])
        self.assertFalse(saved['measurement_clock_verified'])
        self.assertTrue((self.root/record['id']/'color.jpg').is_file())
        with self.assertRaisesRegex(ValueError, '이미 저장'):
            self.s.capture()

    def test_execution_cannot_be_unlocked_by_request_payload(self):
        self.settle()
        with self.assertRaisesRegex(ValueError, '실기'):
            self.s.execute({'approved': True, 'mode': 'live'})


if __name__ == '__main__':
    unittest.main()
