"""Stage 5 결과 확인용 영상.

위: 머리 카메라 영상 + 현재 단계, 사이클 번호, 직전에 놓은 결과
아래: 전체 단계 띠(APPROACH/TRANSPORT/MOVE_TO_NEXT), 사이클 번호와 성공(O)/실패(X), 빨간 세로선이 현재 프레임

실행: python visualize.py
설정: configs/data.yaml (데이터셋), 결과는 output/<데이터셋 이름>/cycle_state.mp4
"""
import json
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
COLORS = {'APPROACH': '#1f77b4', 'TRANSPORT': '#2ca02c', 'MOVE_TO_NEXT': '#7f7f7f'}
WIDTH, GRAPH_HEIGHT = 640, 170


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


def draw_graph(frames, cycles, fps):
    # 전체 단계 띠를 한 번만 그리고, 시간 -> x 픽셀 변환 정보를 함께 돌려줌
    end = len(frames) / fps
    fig, ax = plt.subplots(figsize=(WIDTH / 100, GRAPH_HEIGHT / 100), dpi=100)
    start = 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or frames[i]['phase'] != frames[start]['phase']:
            ax.axvspan(start / fps, i / fps, color=COLORS[frames[start]['phase']], alpha=.6, lw=0)
            start = i
    t0 = frames[0]['time_s']
    for c in cycles:
        mid = ((c['grasp_s'] + (c['release_s'] or frames[-1]['time_s'])) / 2 - t0)
        ax.text(mid, .5, f'#{c["cycle"]} {"O" if c["success"] else "X"}', ha='center', va='center', fontsize=8, color='white')
    ax.set_yticks([])
    ax.set_xlim(0, end)
    ax.set_xlabel('time (s)', fontsize=7)
    ax.tick_params(labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=.6) for c in COLORS.values()]
    fig.legend(handles, list(COLORS), loc='upper center', ncol=3, fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .85))
    fig.canvas.draw()
    image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR)
    (x0, top), (x1, bottom) = ax.transData.transform([(0, ax.get_ylim()[1]), (end, ax.get_ylim()[0])])
    plt.close(fig)
    return image, (x0, x1, end), (GRAPH_HEIGHT - int(top), GRAPH_HEIGHT - int(bottom))


def main():
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    result = Path(__file__).resolve().parent / 'output' / dataset.name
    out = result / 'cycle_state.mp4'

    report = json.loads((result / 'report.json').read_text())
    frames, cycles = report['frames'], report['cycles']
    cap = cv2.VideoCapture(str(dataset / VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
    height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * WIDTH / cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    graph, (x0, x1, end), (y_top, y_bottom) = draw_graph(frames, cycles, fps)
    by_cycle = {c['cycle']: c for c in cycles}

    # 프레임을 ffmpeg로 바로 넘겨 H.264로 저장 (중간 파일 없음)
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{WIDTH}x{height + GRAPH_HEIGHT}', '-r', str(fps), '-i', '-',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                              stdin=subprocess.PIPE)
    for i, row in enumerate(frames):
        ok, image = cap.read()
        assert ok, f'video ended at frame {i}'
        image = cv2.resize(image, (WIDTH, height))
        cycle = f'  cycle {row["cycle"]}' if row['cycle'] else ''
        cv2.putText(image, f'{i / fps:6.2f}s{cycle}', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.putText(image, row['phase'], (10, 52), cv2.FONT_HERSHEY_SIMPLEX, .7, bgr(COLORS[row['phase']]), 2)
        # 놓은 뒤에는 그 사이클의 결과(놓은 위치, 성공 여부) 표시
        if row['phase'] == 'MOVE_TO_NEXT':
            c = by_cycle[row['cycle']]
            text = f'placed: {c["place_location"]}  {"SUCCESS" if c["success"] else "FAIL " + ",".join(c["issues"])}'
            cv2.putText(image, text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, .55, (60, 220, 60) if c['success'] else (60, 60, 230), 2)
        panel = graph.copy()
        x = int(round(x0 + (i + .5) / fps / end * (x1 - x0)))
        cv2.line(panel, (x, y_top), (x, y_bottom), (0, 0, 255), 1)
        ffmpeg.stdin.write(np.vstack([image, panel]).tobytes())
    cap.release()
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    print(out)


if __name__ == '__main__':
    main()
