"""Bind saved SDK calibration to the DDS source; never open the camera."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

import cv2
import numpy as np

CONFIG_SHA = 'c860e6f624493989c7c0fe48ff344e129a4688fe54855ccf293a0cc5e644245d'
REMOTE_CHECK = '''import glob,json,hashlib
from pathlib import Path
usb=[]
for d in glob.glob('/sys/bus/usb/devices/*'):
 try:
  if Path(d+'/idVendor').read_text().strip()=='8086' and Path(d+'/idProduct').read_text().strip()=='0b07':
   usb.append({k:Path(d+'/'+k).read_text().strip() for k in ['serial','speed','product']})
 except OSError:pass
print(json.dumps({'usb':usb,'config_sha256':hashlib.sha256(Path('/robros/camera/config/config.json').read_bytes()).hexdigest()}))
'''


def decode_depth(payload, encoding, size):
    match = re.fullmatch(r'16UC1;raw;(\d+)x(\d+)', encoding)
    if not match or tuple(map(int, match.groups())) != tuple(size):
        raise ValueError('Aligned depth format/resolution mismatch')
    w, h = size
    if len(payload) != w*h*2:
        raise ValueError('Depth payload size mismatch')
    return np.frombuffer(payload, dtype='<u2').reshape(h, w)


class CameraCalibration:
    config_sha256 = CONFIG_SHA

    def __init__(self, path, clock=time.time):
        self.path = Path(path).resolve(); raw = self.path.read_bytes()
        self.data = json.loads(raw); self.sha256 = hashlib.sha256(raw).hexdigest()
        self.clock = clock; self.lock = threading.RLock()
        self.verified_at = None; self.identity = None; self.error = '카메라 식별 확인 대기'
        self.camera = next(p for p in self.data['profiles'] if p['format_name']=='RGB8')
        self.for_shape(self.camera['width'], self.camera['height'])

    def for_shape(self, w, h):
        p = self.camera
        if (w,h) != (p['width'],p['height']):raise ValueError('RGB resolution differs from saved calibration')
        values = [p[k] for k in ('fx','fy','cx','cy')] + p['coeffs']
        if not np.isfinite(np.asarray(values, float)).all() or min(p['fx'],p['fy'])<=0:
            raise ValueError('Invalid camera intrinsics')
        # Inverse Brown cannot be passed as forward OpenCV distortion unless zero.
        if len(p['coeffs'])!=5 or p['model'] not in (0,2,4):raise ValueError('Unsupported distortion model')
        if p['model'] in (0,2) and any(p['coeffs']):raise ValueError('Nonzero inverse distortion needs explicit conversion')
        return dict(K=[[p['fx'],0,p['cx']],[0,p['fy'],p['cy']],[0,0,1]],
                    D=list(p['coeffs']), distortion_model_rs2=p['model'],
                    model='opencv_pinhole', distortion=list(p['coeffs']),
                    image_width=w,image_height=h,coordinate_frame='color_optical',
                    calibration_sha256=self.sha256,sdk_serial=self.data['device']['serial'])

    def accept_identity(self, live):
        with self.lock:
            self.verified_at=None;self.error='카메라 식별값 또는 설정 불일치'
            if len(live['usb'])!=1 or live['usb'][0]['serial']!=self.data['usb_descriptor_serial']:
                raise ValueError(self.error)
            if live['config_sha256']!=self.config_sha256:raise ValueError(self.error)
            self.identity=copy.deepcopy(live);self.verified_at=self.clock();self.error=''

    def refresh_identity(self):
        try:
            # The manufacturer's pixi environment prepends its own OpenSSL to
            # LD_LIBRARY_PATH.  Inheriting that path makes the system ssh
            # binary fail before connecting (OpenSSL version mismatch).  The
            # identity probe is an external system command, so give it the
            # system loader environment without changing the parent process.
            ssh_env = os.environ.copy()
            ssh_env.pop('LD_LIBRARY_PATH', None)
            r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','Igris-c','/usr/bin/python3 -'],
                             input=REMOTE_CHECK,text=True,capture_output=True,timeout=8,
                             env=ssh_env)
            if r.returncode:raise ValueError('카메라 식별 SSH 확인 실패')
            self.accept_identity(json.loads(r.stdout))
        except Exception as exc:
            with self.lock:self.verified_at=None;self.error=str(exc)

    def status(self):
        with self.lock:
            valid=self.verified_at is not None and 0<=self.clock()-self.verified_at<15
            return dict(binding_valid=valid,verified_unix_s=self.verified_at,
                        error=self.error or ('' if valid else '카메라 식별 확인 만료'),
                        identity=copy.deepcopy(self.identity),sdk_serial=self.data['device']['serial'],
                        usb_descriptor_serial=self.data['usb_descriptor_serial'],calibration_sha256=self.sha256,
                        identity_scope='USB and config via SSH; DDS frames have no serial',
                        depth_aligned_to='color',depth_units_m=None)


def board_pose(detection, camera):
    """Metric RGB PnP diagnostic, with planar ambiguity and reprojection checks."""
    if detection['corner_count']<8:raise ValueError('Too few board corners')
    board=cv2.aruco.CharucoBoard((5,7),.025,.018,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    ids=np.asarray(detection['corner_ids'],np.int32)
    if board.checkCharucoCornersCollinear(ids):raise ValueError('Collinear board corners')
    obj=board.getChessboardCorners()[ids].astype(float)
    pix=np.asarray(detection['corners_px'],float);k=np.asarray(camera['K']);d=np.asarray(camera['D'])
    _,rv,tv,_=cv2.solvePnPGeneric(obj,pix,k,d,flags=cv2.SOLVEPNP_IPPE)
    candidates=[]
    for r,t in zip(rv,tv):
        if np.min((cv2.Rodrigues(r)[0]@obj.T+t.reshape(3,1))[2])<=0:continue
        pred=cv2.projectPoints(obj,r,t,k,d)[0].reshape(-1,2)
        candidates.append((float(np.sqrt(np.mean(np.sum((pred-pix)**2,axis=1)))),r,t))
    candidates.sort(key=lambda x:x[0])
    if not candidates:raise ValueError('No positive-depth board pose')
    if len(candidates)>1:
        angle=np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(candidates[0][1])[0].T@cv2.Rodrigues(candidates[1][1])[0])[0])
        if candidates[1][0]-candidates[0][0]<.1 and angle>np.deg2rad(3):raise ValueError('Ambiguous planar board pose')
    _,r,t=candidates[0];r,t=cv2.solvePnPRefineLM(obj,pix,k,d,r,t)
    rot=cv2.Rodrigues(r)[0]
    if np.min((rot@obj.T+t.reshape(3,1))[2])<=0:raise ValueError('Refined board behind camera')
    pred=cv2.projectPoints(obj,r,t,k,d)[0].reshape(-1,2)
    rms=float(np.sqrt(np.mean(np.sum((pred-pix)**2,axis=1))))
    if not np.isfinite(rms) or rms>1.5:raise ValueError('Board reprojection RMS exceeds 1.5px')
    transform=np.eye(4);transform[:3,:3]=rot;transform[:3,3]=t.ravel()
    center=rot@np.array([.125/2,.175/2,0])+t.ravel()
    return dict(T_camera_board=transform.tolist(),reprojection_rms_px=rms,
                board_center_distance_m=float(np.linalg.norm(center)),metric='RGB PnP; not hand-eye validation')
