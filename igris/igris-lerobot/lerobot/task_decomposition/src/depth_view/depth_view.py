"""로봇 머리 RealSense D435의 color와 depth를 실시간으로 나란히 띄워 확인.

공통 igris-lerobot/igris_io.py로 DDS sensor/d435_color(JPEG), sensor/d435_depth(압축 안 된 uint16 640x480)를 받는다.
화면: 왼쪽 color, 오른쪽 depth 컬러맵 (측정 안 된 픽셀 0은 검정, 가운데 십자 지점의 원본 값 표시)

실행: IGRIS_DDS_INTERFACE=<랜카드 이름, USB LAN en8 / Wi-Fi en0> python depth_view.py  (창에서 q로 종료)
설정: configs/depth_view.yaml
"""
from pathlib import Path
import sys

import cv2
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
# igris_io와 messages는 설치된 패키지가 아니라 상위 igris-lerobot 폴더의 공통 코드라서 import 전에 경로를 추가
sys.path.insert(0, str(ROOT.parent.parent))
import igris_io  # noqa: E402


def main():
    cfg = OmegaConf.load(ROOT / 'configs/depth_view.yaml')
    # 로봇 호기 네임스페이스, D435 두 채널만 받음, connect_s초 안에 관절 값이 안 오면 에러
    igris_io.NS = cfg.namespace
    igris_io.CAMERAS = ['d435_color', 'd435_depth']
    rx = igris_io.IgrisReceiver(want_cameras=True, want_tactile=False).start(wait=cfg.connect_s)
    print('연결됨. 창에서 q로 종료')
    while cv2.waitKey(30) != ord('q'):
        images = rx.get()['images']
        if 'd435_color' not in images or 'd435_depth' not in images:
            continue
        color = cv2.imdecode(np.frombuffer(images['d435_color'], np.uint8), cv2.IMREAD_COLOR)
        depth = np.frombuffer(images['d435_depth'], np.uint16).reshape(color.shape[:2])
        # 0 ~ max_mm를 컬러맵으로, 0(측정 안 됨)은 검정
        view = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(depth, 0, cfg.max_mm), alpha=255 / cfg.max_mm), cv2.COLORMAP_JET)
        view[depth == 0] = 0
        h, w = depth.shape
        cv2.drawMarker(view, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, f'center {depth[h // 2, w // 2]} mm', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.imshow('d435 color | depth', np.hstack([color, view]))
    rx.stop()


if __name__ == '__main__':
    main()
