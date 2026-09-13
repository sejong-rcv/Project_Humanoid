import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from igris_capture_control.camera_calibration import CameraCalibration, decode_depth, board_pose
from igris_capture_control.capture_session import CaptureSession, read_rgbd_packet

CAL = Path(__file__).resolve().parents[1] / 'configs/d435_215222076321.json'


class RGBDTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.now = 100.
        self.cal = CameraCalibration(CAL, clock=lambda: self.now)
        self.cal.accept_identity({'usb': [{'serial': '211323028391'}],
                                  'config_sha256': self.cal.config_sha256})

    def test_rgb_and_aligned_depth_use_rgb_intrinsics(self):
        camera = self.cal.for_shape(640, 480)
        self.assertAlmostEqual(camera['K'][0][0], 608.0528564453125)
        self.assertEqual(camera['D'], [0]*5)
        with self.assertRaises(ValueError): self.cal.for_shape(1280, 720)

    def test_identity_change_and_expired_verification_block_calibration(self):
        with self.assertRaises(ValueError):
            self.cal.accept_identity({'usb': [{'serial': 'old-camera'}], 'config_sha256': self.cal.config_sha256})
        self.assertFalse(self.cal.status()['binding_valid'])

    def test_identity_probe_does_not_leak_vendor_library_path_to_system_ssh(self):
        live = {'usb': [{'serial': '211323028391'}],
                'config_sha256': self.cal.config_sha256}
        completed = type('Completed', (), {
            'returncode': 0,
            'stdout': json.dumps(live),
            'stderr': '',
        })()
        with patch.dict('os.environ', {'LD_LIBRARY_PATH': '/vendor/openssl'}, clear=False):
            with patch('igris_capture_control.camera_calibration.subprocess.run', return_value=completed) as run:
                self.cal.refresh_identity()
        self.assertNotIn('LD_LIBRARY_PATH', run.call_args.kwargs['env'])
        self.assertTrue(self.cal.status()['binding_valid'])

        self.cal.accept_identity({'usb': [{'serial': '211323028391'}], 'config_sha256': self.cal.config_sha256})
        self.now += 16
        self.assertFalse(self.cal.status()['binding_valid'])

    def test_nan_and_configuration_change_are_rejected(self):
        data=json.loads(CAL.read_text())
        next(p for p in data['profiles'] if p['format_name']=='RGB8')['fx']=float('nan')
        p=self.root/'invalid.json';p.write_text(json.dumps(data))
        with self.assertRaises(ValueError):CameraCalibration(p)
        with self.assertRaises(ValueError):
            self.cal.accept_identity({'usb':[{'serial':'211323028391'}],'config_sha256':'changed'})
        self.assertFalse(self.cal.status()['binding_valid'])

    def test_metric_board_pose_from_known_projected_corners(self):
        camera=self.cal.for_shape(640,480)
        board=cv2.aruco.CharucoBoard((5,7),.025,.018,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        r=np.array([.3,-.2,.1]);t=np.array([-.06,-.09,.38])
        px=cv2.projectPoints(board.getChessboardCorners(),r,t,np.array(camera['K']),np.array(camera['D']))[0]
        pose=board_pose(dict(corner_count=24,corner_ids=list(range(24)),corners_px=px.reshape(-1,2).tolist()),camera)
        self.assertLess(pose['reprojection_rms_px'],.001)
        self.assertTrue(np.allclose(np.array(pose['T_camera_board'])[:3,3],t,atol=1e-5))

    def test_packet_has_exact_color_and_depth_payloads(self):
        jpeg = cv2.imencode('.jpg', np.zeros((480,640,3), np.uint8))[1].tobytes()
        raw = np.full((480,640), 380, '<u2').tobytes()
        m = dict(color_payload_bytes=len(jpeg), depth_payload_bytes=len(raw))
        p = self.root/'frame.packet'; p.write_bytes(json.dumps(m).encode()+b'\n'+jpeg+raw)
        meta, color, depth = read_rgbd_packet(p)
        self.assertEqual(color, jpeg); self.assertEqual(depth, raw)
        self.assertEqual(decode_depth(raw, '16UC1;raw;640x480', (640,480))[0,0], 380)
        with self.assertRaises(ValueError): decode_depth(raw[:-1], '16UC1;raw;640x480', (640,480))
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaises(ValueError): read_rgbd_packet(p)

    def test_capture_saves_rgb_depth_calibration_without_claiming_sync(self):
        board=cv2.aruco.CharucoBoard((5,7),.025,.018,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        im=np.full((480,640),255,np.uint8); im[65:415,195:445]=board.generateImage((250,350))
        jpeg=cv2.imencode('.jpg',im)[1].tobytes(); raw=np.full((480,640),380,'<u2').tobytes()
        s=CaptureSession(self.root/'samples',clock=lambda:self.now,calibration=self.cal)
        for i in range(12):
            meta=dict(camera_received_unix_s=self.now,low_received_unix_s=self.now,robot_received_unix_s=self.now,
                      camera_frames=i+1,camera_source_sec=100,camera_source_nanosec=i*1000000,
                      depth_received_unix_s=self.now,depth_source_sec=100,depth_source_nanosec=i*1000000,
                      depth_format='16UC1;raw;640x480',depth_frames=i+1,q=[0.]*31,dq=[0.]*31)
            s.ingest(meta,jpeg,raw); self.now+=.1
        result=s.capture(); dest=Path(result['path']); record=json.loads((dest/'metadata.json').read_text())
        self.assertTrue(record['camera_intrinsics']['K'][0][0]>600)
        self.assertEqual(record['depth']['aligned_to'],'color')
        self.assertIsNone(record['depth']['depth_units_m'])
        self.assertFalse(record['measurement_clock_verified'])
        self.assertFalse(record['valid_for_calibration'])
        self.assertEqual(np.load(dest/'depth_raw.npy').dtype, np.dtype('uint16'))
        self.assertTrue((dest/'calibration.json').exists())


if __name__=='__main__':unittest.main()
