"""Stage 1 검출 결과 확인용 영상: 머리 카메라 영상 위에 DART 마스크를 클래스별 색으로 칠한다.

검출하지 않은 프레임(처리 간격 사이)은 직전 검출 결과를 그대로 그려 원래 속도로 재생한다.

실행: python visualize.py
설정: configs/data.yaml (데이터셋), 결과는 output/<데이터셋 이름>/segmentation.mp4
"""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
# 클래스별 색 (BGR)
COLORS = {'gloved hand': (220, 80, 200), 'cardboard box': (60, 200, 60), 'wire cage cart': (0, 220, 255)}
WIDTH = 640


def main():
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    result = Path(__file__).resolve().parent / 'output' / dataset.name
    out = result / 'segmentation.mp4'

    report = json.loads((result / 'report.json').read_text())
    detected = set(report['frames'])
    cap = cv2.VideoCapture(report['video'])
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = WIDTH / cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale)

    # 프레임을 ffmpeg로 바로 넘겨 H.264로 저장 (중간 파일 없음)
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{WIDTH}x{height}', '-r', str(fps), '-i', '-',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                              stdin=subprocess.PIPE)
    objects, source = [], None
    for frame in range(count):
        ok, bgr = cap.read()
        assert ok, f'video ended at frame {frame}'
        # 검출한 프레임이면 결과를 새로 읽고, 아니면 직전 결과 유지
        if frame in detected:
            det = json.loads((result / 'frames' / f'{frame:05d}_detections.json').read_text())
            with np.load(result / 'frames' / f'{frame:05d}_masks.npz') as data:
                masks = data['masks']
            objects = [(name, cv2.resize(mask.astype(np.uint8), (WIDTH, height), interpolation=cv2.INTER_NEAREST).astype(bool))
                       for name, mask in zip(det['names'], masks)]
            source = frame
        image = cv2.resize(bgr, (WIDTH, height))
        # 마스크를 클래스별 색으로 반투명하게 칠함
        overlay = image.copy()
        for name, mask in objects:
            overlay[mask] = COLORS.get(name, (255, 255, 255))
        image = cv2.addWeighted(overlay, .45, image, .55, 0)
        hands = sum(name == 'gloved hand' for name, _ in objects)
        boxes = sum(name == 'cardboard box' for name, _ in objects)
        carts = sum(name == 'wire cage cart' for name, _ in objects)
        cv2.putText(image, f'{frame / fps:6.2f}s  frame {frame}  det {source}  hand {hands}  box {boxes}  cart {carts}',
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        ffmpeg.stdin.write(image.tobytes())
    cap.release()
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    print(out)


if __name__ == '__main__':
    main()
