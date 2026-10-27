"""Stage 1 관절 토크 결과 확인용 영상.

위: 머리 카메라 영상 (현재 시각, 구간, 조임 점수 표시)
아래: 조임 점수 그래프 (회색 = 원래 값, 검은 선 = 평활화, 초록/빨강 선 = on/off 기준,
      배경색 = 구간, 진빨강 점선 = SUDDEN_SLIP), 빨간 세로선이 현재 프레임
구간: FREE -> GRASP(잡음) -> LIFT 이벤트부터 TRANSPORT(들고 이송) -> RELEASE_START 이벤트부터 RELEASING(놓는 중) -> FREE
SUDDEN_SLIP이 나면 영상 위에 1.5초 동안 표시

실행: python visualize.py
설정: configs/data.yaml (데이터셋, 관절 설정 파일), 결과는 output/<데이터셋 이름>/joint_state.mp4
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

VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
ROOT = Path(__file__).resolve().parents[3]
COLORS = {'FREE': '#7f7f7f', 'GRASP': '#98df8a', 'TRANSPORT': '#2ca02c', 'RELEASING': '#ff7f0e'}
SLIP = '#b00000'
WIDTH, GRAPH_HEIGHT = 640, 240


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


def phases(rows):
    # 관절 상태(GRASP/FREE)를 LIFT, RELEASE_START 이벤트로 나눠 프레임별 구간 이름
    out, phase = [], 'FREE'
    for r in rows:
        if r['state'] == 'FREE':
            phase = 'FREE'
        elif phase == 'FREE':
            phase = 'GRASP'
        if r['state'] == 'GRASP' and r['event'] == 'LIFT':
            phase = 'TRANSPORT'
        if r['state'] == 'GRASP' and r['event'] == 'RELEASE_START':
            phase = 'RELEASING'
        out.append(phase)
    return out


def draw_graph(rows, states, fps, cfg):
    # 에피소드 전체 그래프를 한 번만 그리고, 시간 -> x 픽셀 변환 정보를 함께 돌려줌
    end = len(rows) / fps
    t = np.arange(len(rows)) / fps
    fig, ax = plt.subplots(figsize=(WIDTH / 100, GRAPH_HEIGHT / 100), dpi=100)
    # 같은 상태가 이어지는 구간마다 배경색
    start = 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            ax.axvspan(t[start], i / fps, color=COLORS[states[start]], alpha=.3, lw=0)
            start = i
    ax.plot(t, [r['squeeze_raw'] for r in rows], color='#999999', lw=.6)
    ax.plot(t, [r['squeeze'] for r in rows], color='k', lw=.8)
    ax.axhline(cfg.on_nm, color='#2ca02c', lw=.8, ls='--')
    ax.axhline(cfg.off_nm, color='#d62728', lw=.8, ls='--')
    for i, r in enumerate(rows):
        if r['event'] == 'SUDDEN_SLIP':
            ax.axvline(i / fps, color=SLIP, lw=1, ls=':')
    ax.set_ylabel('squeeze (Nm)', fontsize=7)
    ax.set_xlabel('time (s)', fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_xlim(0, end)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=.3) for c in COLORS.values()]
    fig.legend(handles, list(COLORS), loc='upper center', ncol=len(COLORS), fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92))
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
    out = result / 'joint_state.mp4'
    cfg = OmegaConf.load(ROOT / run.joint).joint

    rows = json.loads((result / 'report.json').read_text())['rows']
    cap = cv2.VideoCapture(str(dataset / VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    # report의 행 = 영상 프레임 (같은 번호끼리 동기화)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(rows)
    video_height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * WIDTH / cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    states = phases(rows)
    graph, (x0, x1, end), (y_top, y_bottom) = draw_graph(rows, states, fps, cfg)
    # 프레임을 ffmpeg로 바로 넘겨 H.264로 저장 (중간 파일 없음)
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{WIDTH}x{video_height + GRAPH_HEIGHT}', '-r', str(fps), '-i', '-',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                              stdin=subprocess.PIPE)
    slip_frame = None
    for i, row in enumerate(tqdm(rows, desc=f'joint video {dataset.name}', unit='frame')):
        if row['event'] == 'SUDDEN_SLIP':
            slip_frame = i
        ok, frame = cap.read()
        assert ok, f'video ended at frame {i}'
        frame = cv2.resize(frame, (WIDTH, video_height))
        cv2.putText(frame, f'{i / fps:6.2f}s  frame {i}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.putText(frame, f'{states[i]}  squeeze {row["squeeze"]:5.2f} Nm', (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, bgr(COLORS[states[i]]), 2)
        if slip_frame is not None and i - slip_frame < 1.5 * fps:
            cv2.putText(frame, 'SUDDEN SLIP: box lost while gripping', (10, 85), cv2.FONT_HERSHEY_SIMPLEX, .7, bgr(SLIP), 2)
        panel = graph.copy()
        # 현재 프레임 위치에 세로선
        x = int(round(x0 + (i + .5) / fps / end * (x1 - x0)))
        cv2.line(panel, (x, y_top), (x, y_bottom), (0, 0, 255), 1)
        ffmpeg.stdin.write(np.vstack([frame, panel]).tobytes())
    cap.release()
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    print(out)


if __name__ == '__main__':
    main()
