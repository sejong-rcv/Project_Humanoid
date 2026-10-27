"""Stage 1 장소 판정 결과 확인용 영상.

위: 머리 카메라 영상 (현재 시각, 판정한 장소, 장소별 맞는 점 수)
    점 = 추적 중인 기준 점 (장소 색 = 기준 이미지와 배치가 맞는 점, 회색 = 보이지만 안 맞는 점)
아래: 장소별 맞는 점 수 그래프 (배경색 = 판정한 장소, 검은 점선 = floor), 빨간 세로선이 현재 프레임

실행: python visualize.py
설정: configs/data.yaml (데이터셋), configs/scene.yaml, 결과는 output/<데이터셋 이름>/scene.mp4
"""
from bisect import bisect_right
import json
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
ROOT = Path(__file__).resolve().parents[3]
PALETTE = ['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd']
UNKNOWN = '#7f7f7f'
GRAPH_HEIGHT = 240


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


def draw_graph(rows, colors, cfg, width, end):
    # 전체 그래프를 한 번만 그리고, 시간 -> x 픽셀 변환 정보를 함께 돌려줌
    fig, ax = plt.subplots(figsize=(width / 100, GRAPH_HEIGHT / 100), dpi=100)
    times = [r['time_s'] for r in rows]
    # 판정한 장소 구간마다 배경색
    for r, t1 in zip(rows, times[1:] + [end]):
        if r['zone'] != 'UNKNOWN':
            ax.axvspan(r['time_s'], t1, color=colors[r['zone']], alpha=.25, lw=0)
    for zone, color in colors.items():
        ax.plot(times, [r['scores'][zone] for r in rows], color=color, lw=1, label=zone)
    ax.axhline(cfg.floor, color='k', lw=.8, ls='--')
    ax.set_ylabel('inlier points', fontsize=7)
    ax.set_xlabel('time (s)', fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_xlim(0, end)
    ax.legend(fontsize=6, loc='upper right', frameon=False)
    fig.tight_layout()
    fig.canvas.draw()
    image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR)
    # matplotlib 좌표(아래가 0) -> 이미지 좌표(위가 0)
    (x0, top), (x1, bottom) = ax.transData.transform([(0, ax.get_ylim()[1]), (end, ax.get_ylim()[0])])
    plt.close(fig)
    return image, (x0, x1), (GRAPH_HEIGHT - int(top), GRAPH_HEIGHT - int(bottom))


def main():
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    cfg = OmegaConf.load(ROOT / 'configs/scene.yaml').scene
    result = Path(__file__).resolve().parent / 'output' / dataset.name
    out = result / 'scene.mp4'
    rows = json.loads((result / 'report.json').read_text())['rows']
    frames = [r['frame'] for r in rows]
    # 장소 이름 = 기준 이미지 폴더 이름
    colors = dict(zip(sorted(rows[0]['scores']), PALETTE))

    cap = cv2.VideoCapture(str(dataset / VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    graph, (x0, x1), (y_top, y_bottom) = draw_graph(rows, colors, cfg, width, count / fps)
    # 프레임을 ffmpeg로 바로 넘겨 H.264로 저장 (중간 파일 없음)
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{width}x{height + GRAPH_HEIGHT}', '-r', str(fps), '-i', '-',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                              stdin=subprocess.PIPE)
    for i in tqdm(range(count), desc=f'scene video {dataset.name}', unit='frame'):
        ok, frame = cap.read()
        assert ok, f'video ended at frame {i}'
        # 판정한 프레임 중 가장 최근 결과
        row = rows[max(bisect_right(frames, i) - 1, 0)]
        for key, bank in row['banks'].items():
            inliers = set(bank['inliers'])
            for j in bank['usable']:
                color = bgr(colors[key.split('/')[0]]) if j in inliers else (160, 160, 160)
                cv2.circle(frame, tuple(int(round(v)) for v in bank['xy'][j]), 3, color, -1)
        cv2.putText(frame, f'{i / fps:6.2f}s  frame {i}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.putText(frame, row['zone'], (10, 55), cv2.FONT_HERSHEY_SIMPLEX, .8, bgr(colors.get(row['zone'], UNKNOWN)), 2)
        cv2.putText(frame, '  '.join(f'{z} {s}' for z, s in row['scores'].items()), (10, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
        panel = graph.copy()
        # 현재 프레임 위치에 세로선
        x = int(round(x0 + (i + .5) / count * (x1 - x0)))
        cv2.line(panel, (x, y_top), (x, y_bottom), (0, 0, 255), 1)
        ffmpeg.stdin.write(np.vstack([frame, panel]).tobytes())
    cap.release()
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    print(out)


if __name__ == '__main__':
    main()
