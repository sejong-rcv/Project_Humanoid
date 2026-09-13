"""Single-pose capture review. No DDS publisher or startup service is owned here."""
from collections import deque
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from .dds import URDF_NAMES
from .camera_calibration import decode_depth, board_pose

MOVING = tuple(range(15, 22)) + (29, 30)


def read_packet(path):
    metadata, jpeg, _ = read_rgbd_packet(path)
    return metadata, jpeg


def read_rgbd_packet(path):
    header, payload = Path(path).read_bytes().split(b'\n', 1)
    metadata = json.loads(header)
    color_size = metadata.get('color_payload_bytes', len(payload))
    depth_size = metadata.get('depth_payload_bytes', 0)
    if (type(color_size) is not int or type(depth_size) is not int or
            color_size <= 0 or depth_size < 0 or color_size+depth_size != len(payload)):
        raise ValueError('RGB-D packet payload size mismatch')
    jpeg, depth = payload[:color_size], payload[color_size:]
    if not jpeg.startswith(b'\xff\xd8'):
        raise ValueError('JPEG packet missing')
    return metadata, jpeg, depth


def detect_board(jpeg):
    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError('JPEG decode failed')
    board = cv2.aruco.CharucoBoard((5, 7), .025, .018,
                                 cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    detector = cv2.aruco.CharucoDetector(board)
    cc, ci, _, mi = detector.detectBoard(im)
    preprocess = 'raw'
    raw_count = 0 if ci is None else len(ci)
    if raw_count < 8:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        next_cc, next_ci, _, next_mi = detector.detectBoard(enhanced)
        next_count = 0 if next_ci is None else len(next_ci)
        if next_count > raw_count:
            cc, ci, mi = next_cc, next_ci, next_mi
            preprocess = 'clahe'
    points = np.empty((0, 2)) if cc is None else np.asarray(cc).reshape(-1, 2)
    ids = [] if ci is None else np.asarray(ci).reshape(-1).tolist()
    # OpenCV 5 returns Nx2; manual annotation also accepts older Nx1x2 bindings.
    for pt in points:
        cv2.circle(im, tuple(np.rint(pt).astype(int)), 3, (0, 255, 0), -1)
    return dict(corner_count=len(ids), corner_ids=ids, corners_px=points.tolist(),
                marker_count=0 if mi is None else np.asarray(mi).size,
                detector_preprocess=preprocess,
                image_size=[im.shape[1], im.shape[0]]), cv2.imencode('.jpg', im)[1].tobytes()


def target_for(current, named):
    q = np.array(current, dtype=float).copy()
    if q.shape != (31,) or not np.isfinite(q).all():
        raise ValueError('31 finite measured joints required')
    for i in MOVING:
        q[i] = named[URDF_NAMES[i]]
    return q


class CaptureSession:
    def __init__(self, output, clock=time.time, calibration=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.lock = threading.RLock()
        self.history = deque()
        self.latest = None
        self.jpeg = self.annotated = None
        self.detection = dict(corner_count=0, marker_count=0)
        self.saved = []
        self.saved_frames = set()
        self.preview = None
        self.calibration = calibration
        self.depth_payload = b''
        self.depth = None
        self.camera_intrinsics = None
        self.calibration_error = ''
        self.pose = None
        self.pose_error = ''
        for path in sorted(self.output.glob('sample_*/metadata.json')):
            try:
                record=json.loads(path.read_text())
                self.saved.append(dict(id=record['id'],corners=record['detection']['corner_count'],path=str(path.parent)))
                self.saved_frames.add(record['observation']['camera_frames'])
            except (OSError,ValueError,KeyError):continue

    def ingest(self, metadata, jpeg, depth_payload=b''):
        with self.lock:
            if self.latest and metadata['camera_frames'] == self.latest['camera_frames']:
                return
        detection, annotated = detect_board(jpeg)
        camera = depth = pose = None
        calibration_error = pose_error = ''
        if self.calibration:
            try:
                if not self.calibration.status()['binding_valid']:
                    raise ValueError(self.calibration.status()['error'])
                camera = self.calibration.for_shape(*detection['image_size'])
                depth = decode_depth(depth_payload, metadata.get('depth_format',''), detection['image_size'])
                try:pose = board_pose(detection, camera)
                except (ValueError, cv2.error) as exc:pose_error = str(exc)
            except ValueError as exc:calibration_error = str(exc)
        with self.lock:
            self.latest, self.jpeg, self.annotated = metadata, jpeg, annotated
            self.detection = detection
            self.camera_intrinsics, self.depth, self.pose = camera, depth, pose
            self.calibration_error, self.pose_error = calibration_error, pose_error
            self.depth_payload = depth_payload
            stamp = metadata['low_received_unix_s']
            if not self.history or stamp > self.history[-1][0]:
                self.history.append((stamp, np.asarray(metadata['q']), np.asarray(metadata['dq'])))
            else:
                self.history.clear()
            while self.history and self.history[0][0] < stamp-1.2:
                self.history.popleft()

    def _capture_blocks(self):
        s = self.latest
        if not s:
            return ['영상·관절 수신 대기']
        now = self.clock()
        blocks = []
        if any(not 0 <= now-s.get(k, 0) < .25 for k in
               ('camera_received_unix_s', 'low_received_unix_s', 'robot_received_unix_s')):
            blocks.append('영상·관절·로봇 상태 수신이 오래됐습니다')
        if abs(s['camera_received_unix_s']-s['low_received_unix_s']) > .02:
            blocks.append('영상·관절의 호스트 수신 시각 차이가 20 ms를 넘습니다')
        stationary = len(self.history) >= 3 and self.history[-1][0]-self.history[0][0] >= .8
        if stationary:
            q = np.asarray([v[1] for v in self.history])
            dq = np.asarray([v[2] for v in self.history])
            stationary = (q.shape[1:] == (31,) and dq.shape == q.shape and
                          np.isfinite(q).all() and np.isfinite(dq).all() and
                          np.max(np.abs(dq[:, list(range(3))+list(range(15,31))])) <= .02 and np.max(np.ptp(q, axis=0)) <= .005)
        if not stationary:
            blocks.append('정지 확인 대기: 0.8초 이상, 상체속도 ≤0.02 rad/s, 전신 변화폭 ≤0.005 rad')
        if self.detection['corner_count'] < 8:
            blocks.append('보드 코너가 8개 미만입니다')
        if s['camera_frames'] in self.saved_frames:
            blocks.append('이 프레임은 이미 저장했습니다')
        if self.calibration:
            if not self.calibration.status()['binding_valid']:
                blocks.append(self.calibration.status()['error'])
            if self.calibration_error:blocks.append(self.calibration_error)
            if not 0 <= now-s.get('depth_received_unix_s',0) < .25:
                blocks.append('Depth 수신이 오래됐습니다')
            try:
                color_ns=int(s['camera_source_sec'])*10**9+int(s['camera_source_nanosec'])
                depth_ns=int(s['depth_source_sec'])*10**9+int(s['depth_source_nanosec'])
                if abs(color_ns-depth_ns)>20_000_000:blocks.append('RGB·Depth 헤더 시각 차이가 20 ms를 넘습니다')
                if abs(s['camera_received_unix_s']-s['depth_received_unix_s'])>.02:
                    blocks.append('RGB·Depth 수신 시각 차이가 20 ms를 넘습니다')
            except (KeyError,ValueError):blocks.append('RGB·Depth 시각 정보가 없습니다')
        return blocks

    def status(self):
        with self.lock:
            blocks = self._capture_blocks()
            live_blocks = ['실기 LowCmd 실행기·중지/유지·제어권 인계 검증이 필요합니다',
                           '보드 장착 상태의 HOME 준비 경로가 확인되지 않았습니다']
            if not self.latest or self.latest.get('robot_state_code') != 3:
                live_blocks.append('로봇이 LOW 모드로 확인되지 않았습니다')
            if not self.preview:
                live_blocks.append('현재 관절값에서 후보 경로를 미리 확인해야 합니다')
            elif not self.preview.get('passes_geometry_screen'):
                live_blocks.append('명목 장착물 경로 검사에서 여유 기준을 통과하지 못했습니다')
            return dict(phase='RAW_CAPTURE_READY' if not blocks else 'OBSERVING',
                        detection=self.detection, can_capture=not blocks, capture_blocks=blocks,
                        can_execute=False, execution_blocks=live_blocks, preview=self.preview,
                        captures=list(self.saved), raw_only=True, valid_for_calibration=False,
                        camera_calibration=self.calibration.status() if self.calibration else None,
                        board_pose=self.pose, board_pose_error=self.pose_error,
                        depth_available=self.depth is not None,
                        actuation_commands_sent=0)

    def capture(self):
        with self.lock:
            blocks = self._capture_blocks()
            if blocks:
                raise ValueError(' / '.join(blocks))
            key = time.strftime('sample_%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
            dest = self.output/key
            dest.mkdir(exist_ok=False)
            record = dict(kind='RAW_STATIONARY_CAMERA_JOINT_OBSERVATION', id=key,
                          observation=self.latest, detection=self.detection,
                          joints_rad=dict(zip(URDF_NAMES, self.latest['q'], strict=True)),
                          board=dict(squares_x=5, squares_y=7, square_length_m=.025,
                                     marker_length_m=.018, dictionary='DICT_4X4_50', legacy_pattern=False),
                          image_sha256=hashlib.sha256(self.jpeg).hexdigest(),
                          settle_samples=len(self.history), selected_preview=self.preview,
                          executed_candidate=None, reached_candidate=False,
                          valid_for_calibration=False, measurement_clock_verified=False,
                          camera_intrinsics=self.camera_intrinsics, actuation_commands_sent=0,
                          limitations=['Host receive pairing is not exposure synchronization',
                                       'Physical mounting transform unverified'])
            if self.calibration:
                record.update(camera_binding=self.calibration.status(), board_pose=self.pose,
                              board_pose_error=self.pose_error,
                              calibration_source_sha256=self.calibration.sha256,
                              depth=dict(file='depth_raw.npy',raw_payload_file='depth.bin',
                                         format=self.latest['depth_format'],aligned_to='color',
                                         camera_intrinsics=self.camera_intrinsics,depth_units_m=None,
                                         synchronized_pair=False,
                                         source_timestamp_delta_ms=abs(
                                             int(self.latest['camera_source_sec'])*10**9+int(self.latest['camera_source_nanosec'])-
                                             int(self.latest['depth_source_sec'])*10**9-int(self.latest['depth_source_nanosec']))/1e6))
                np.save(dest/'depth_raw.npy', self.depth)
                (dest/'depth.bin').write_bytes(self.depth_payload)
                (dest/'calibration.json').write_text(json.dumps(self.calibration.data,indent=2,allow_nan=False)+'\n')
                record['limitations'].append('Depth units and exposure synchronization unverified')
            else:
                record['limitations'].append('Camera intrinsics unavailable')
            (dest/'color.jpg').write_bytes(self.jpeg)
            (dest/'detected.jpg').write_bytes(self.annotated)
            (dest/'metadata.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
            summary = dict(id=key, corners=self.detection['corner_count'], path=str(dest))
            self.saved.append(summary)
            self.saved_frames.add(self.latest['camera_frames'])
            return summary

    def execute(self, request):
        # A browser flag cannot turn unqualified simulation candidates into hardware commands.
        raise ValueError('실기 실행 잠김: '+' / '.join(self.status()['execution_blocks']))
