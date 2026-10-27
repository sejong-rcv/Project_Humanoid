"""Stage 3 결과 확인용 영상.

위: 머리 카메라 영상 + 손(보라)·잡은 박스(초록) 마스크 + 시각, 상태, 박스 ID, 이벤트
아래: 에피소드 전체 상태 띠(상태별 색), 잡음/놓음 이벤트 세로선, 빨간 세로선이 현재 프레임
검출하지 않은 프레임(처리 간격 사이)은 직전 결과를 그대로 그려 원래 속도로 재생한다.

실행: python visualize.py
설정: configs/data.yaml (데이터셋), 결과는 output/<데이터셋 이름>/fusion_state.mp4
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
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
COLORS = {'NO_CONFIRMED_GRASP': '#7f7f7f', 'GRASP_PENDING': '#98df8a', 'GRASPED_CANDIDATE': '#2ca02c', 'GRASP_UNSTABLE': '#e377c2',
          'RELEASE_PENDING': '#ffbb78', 'RELEASE_PENDING_VISUAL': '#ffbb78', 'RELEASE_PENDING_TACTILE': '#ffbb78',
          'PARTIAL_RELEASE_CANDIDATE': '#ffbf00', 'RELEASED_CANDIDATE': '#ff7f0e',
          'HOLD_OR_RELEASE_UNCERTAIN': '#bcbd22', 'UNKNOWN_VISUAL': '#d62728', 'UNKNOWN_TACTILE': '#d62728',
          'TRACK_LOST_UNRESOLVED': '#9467bd'}
EVENTS = {'FUSED_GRASP_CANDIDATE': '#2ca02c', 'FUSED_RELEASE_CANDIDATE': '#ff7f0e'}
HAND, TARGET = (220, 80, 200), (60, 200, 60)
WIDTH, GRAPH_HEIGHT = 640, 200


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


def draw_graph(records, count, fps):
    # 에피소드 전체 상태 띠를 한 번만 그리고, 시간 -> x 픽셀 변환 정보를 함께 돌려줌
    end = count / fps
    fig, ax = plt.subplots(figsize=(WIDTH / 100, GRAPH_HEIGHT / 100), dpi=100)
    starts = [r['frame'] / fps for r in records] + [end]
    for r, t0, t1 in zip(records, starts, starts[1:]):
        ax.axvspan(t0, t1, color=COLORS.get(r['state'], 'k'), lw=0)
        if r['event']:
            ax.axvline(t0, color=EVENTS[r['event']], lw=1.5)
    ax.set_yticks([])
    ax.set_xlim(0, end)
    ax.set_xlabel('time (s)', fontsize=7)
    ax.tick_params(labelsize=7)
    used = list(dict.fromkeys(r['state'] for r in records))
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS.get(s, 'k')) for s in used]
    fig.legend(handles, used, loc='upper center', ncol=3, fontsize=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .72))
    fig.canvas.draw()
    image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR)
    # matplotlib 좌표(아래가 0) -> 이미지 좌표(위가 0)
    (x0, top), (x1, bottom) = ax.transData.transform([(0, ax.get_ylim()[1]), (end, ax.get_ylim()[0])])
    plt.close(fig)
    return image, (x0, x1, end), (GRAPH_HEIGHT - int(top), GRAPH_HEIGHT - int(bottom))


def main():
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    result = Path(__file__).resolve().parent / 'output' / dataset.name
    out = result / 'fusion_state.mp4'

    records = json.loads((result / 'report.json').read_text())['frames']
    by_frame = {r['frame']: r for r in records}
    cap = cv2.VideoCapture(str(dataset / VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * WIDTH / cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    graph, (x0, x1, end), (y_top, y_bottom) = draw_graph(records, count, fps)

    # 프레임을 ffmpeg로 바로 넘겨 H.264로 저장 (중간 파일 없음)
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{WIDTH}x{height + GRAPH_HEIGHT}', '-r', str(fps), '-i', '-',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                              stdin=subprocess.PIPE)
    record = hands = target = None
    last_event, last_event_frame = None, -10 ** 9
    for frame in tqdm(range(count), desc=f'fusion video {dataset.name}', unit='frame'):
        ok, image = cap.read()
        assert ok, f'video ended at frame {frame}'
        # 처리한 프레임이면 결과와 마스크를 새로 읽고, 아니면 직전 결과 유지
        if frame in by_frame:
            record = by_frame[frame]
            with np.load(result / 'masks' / f'{frame:05d}.npz') as data:
                hands, target = [cv2.resize(data[k].astype(np.uint8), (WIDTH, height),
                                            interpolation=cv2.INTER_NEAREST).astype(bool) for k in ('hands', 'target')]
            if record['event']:
                last_event, last_event_frame = record['event'], frame
        image = cv2.resize(image, (WIDTH, height))
        if record is not None:
            overlay = image.copy()
            overlay[hands], overlay[target] = HAND, TARGET
            image = cv2.addWeighted(overlay, .45, image, .55, 0)
            cv2.putText(image, f'{frame / fps:6.2f}s  frame {frame}  box {record["target_id"]}', (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
            cv2.putText(image, record['state'], (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .6, bgr(COLORS.get(record['state'], '#ffffff')), 2)
            # 이벤트는 1초 동안 표시
            if frame - last_event_frame < fps:
                cv2.putText(image, last_event, (10, 74), cv2.FONT_HERSHEY_SIMPLEX, .6, bgr(EVENTS[last_event]), 2)
        panel = graph.copy()
        # 현재 프레임 위치에 세로선
        x = int(round(x0 + (frame + .5) / fps / end * (x1 - x0)))
        cv2.line(panel, (x, y_top), (x, y_bottom), (0, 0, 255), 1)
        ffmpeg.stdin.write(np.vstack([image, panel]).tobytes())
    cap.release()
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    print(out)


if __name__ == '__main__':
    main()
