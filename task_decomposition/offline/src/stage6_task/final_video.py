"""Stage 6: 1~5단계 결과를 한 화면에 모은 최종 확인용 영상.

위: 머리 카메라 + 손(보라)·잡은 박스(초록) 마스크 + 사이클, 작업 단계, 박스 ID, 조임 값,
    놓은 뒤에는 놓은 위치와 성공 여부
아래 (같은 시간축, 빨간 세로선이 현재 프레임):
    1) 작업 단계 띠 (APPROACH / TRANSPORT / MOVE_TO_NEXT), 사이클 번호와 성공(O)/실패(X)
    2) 관절 조임 점수 (Nm), 초록/빨강 점선 = on/off 기준

실행: python final_video.py (입력은 같은 데이터셋 이름의 1~5단계 결과)
설정: configs/data.yaml (데이터셋, 관절 설정 파일), 결과는 output/<데이터셋 이름>/final.mp4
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

VIDEO = 'videos/observation.images.head_cam/chunk-000/file-000.mp4'
ROOT = Path(__file__).resolve().parents[2]
PHASES = {'APPROACH': '#1f77b4', 'TRANSPORT': '#2ca02c', 'MOVE_TO_NEXT': '#7f7f7f'}
HAND, TARGET = (220, 80, 200), (60, 200, 60)
WIDTH, GRAPH_HEIGHT = 640, 220


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


def draw_graph(phases, cycles, squeeze, fps, cfg):
    # 세 그래프를 한 번만 그리고, 시간 -> x 픽셀 변환 정보를 함께 돌려줌
    n = len(phases)
    end, t = n / fps, np.arange(n) / fps
    fig, (ax_phase, ax_joint) = plt.subplots(2, 1, figsize=(WIDTH / 100, GRAPH_HEIGHT / 100), dpi=100,
                                             sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
    start = 0
    for i in range(1, n + 1):
        if i == n or phases[i]['phase'] != phases[start]['phase']:
            ax_phase.axvspan(start / fps, i / fps, color=PHASES[phases[start]['phase']], alpha=.6, lw=0)
            start = i
    t0 = phases[0]['time_s']
    for c in cycles:
        mid = (c['grasp_s'] + (c['release_s'] or phases[-1]['time_s'])) / 2 - t0
        ax_phase.text(mid, .5, f'#{c["cycle"]} {"O" if c["success"] else "X"}', ha='center', va='center', fontsize=7, color='white')
    ax_phase.set_yticks([])
    ax_joint.plot(t, squeeze, color='k', lw=.7)
    ax_joint.axhline(cfg.on_nm, color='#2ca02c', lw=.7, ls='--')
    ax_joint.axhline(cfg.off_nm, color='#d62728', lw=.7, ls='--')
    ax_joint.set_ylabel('squeeze\n(Nm)', fontsize=6)
    ax_joint.set_xlabel('time (s)', fontsize=6)
    for ax in (ax_phase, ax_joint):
        ax.tick_params(labelsize=6)
        ax.set_xlim(0, end)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=.6) for c in PHASES.values()]
    fig.legend(handles, list(PHASES), loc='upper center', ncol=3, fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94), h_pad=.3)
    fig.canvas.draw()
    image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR)
    # matplotlib 좌표(아래가 0) -> 이미지 좌표(위가 0), 세로선은 맨 위 그래프 위부터 맨 아래 그래프 아래까지
    (x0, top), (x1, _) = ax_phase.transData.transform([(0, ax_phase.get_ylim()[1]), (end, 0)])
    bottom = ax_joint.transData.transform((0, ax_joint.get_ylim()[0]))[1]
    plt.close(fig)
    return image, (x0, x1, end), (GRAPH_HEIGHT - int(top), GRAPH_HEIGHT - int(bottom))


def main():
    # 데이터셋과 결과 폴더는 configs/data.yaml에서 정함
    run = OmegaConf.load(ROOT / 'configs/data.yaml')
    dataset = ROOT / run.data
    cfg = OmegaConf.load(ROOT / run.joint).joint
    fusion_dir = ROOT / 'src/stage3_fusion/output' / dataset.name
    out = Path(__file__).resolve().parent / 'output' / dataset.name / 'final.mp4'

    joint = json.loads((ROOT / 'src/stage1_perception/joint/output' / dataset.name / 'report.json').read_text())['rows']
    fusion = {r['frame']: r for r in json.loads((fusion_dir / 'report.json').read_text())['frames']}
    report = json.loads((ROOT / 'src/stage5_cycle/output' / dataset.name / 'report.json').read_text())
    phases, cycles = report['frames'], report['cycles']
    by_cycle = {c['cycle']: c for c in cycles}
    squeeze = [r['squeeze'] for r in joint]

    cap = cv2.VideoCapture(str(dataset / VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(phases) == len(joint)
    height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * WIDTH / cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    graph, (x0, x1, end), (y_top, y_bottom) = draw_graph(phases, cycles, squeeze, fps, cfg)

    out.parent.mkdir(parents=True, exist_ok=True)
    # 프레임을 ffmpeg로 바로 넘겨 H.264로 저장 (중간 파일 없음)
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-nostdin', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{WIDTH}x{height + GRAPH_HEIGHT}', '-r', str(fps), '-i', '-',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                              stdin=subprocess.PIPE)
    hands = target = None
    box = None
    for i, row in enumerate(phases):
        ok, image = cap.read()
        assert ok, f'video ended at frame {i}'
        image = cv2.resize(image, (WIDTH, height))
        # 검출한 프레임이면 마스크를 새로 읽고, 아니면 직전 마스크 유지
        if i in fusion:
            with np.load(fusion_dir / 'masks' / f'{i:05d}.npz') as data:
                hands, target = [cv2.resize(data[k].astype(np.uint8), (WIDTH, height),
                                            interpolation=cv2.INTER_NEAREST).astype(bool) for k in ('hands', 'target')]
            box = fusion[i]['target_id']
        if hands is not None:
            overlay = image.copy()
            overlay[hands], overlay[target] = HAND, TARGET
            image = cv2.addWeighted(overlay, .45, image, .55, 0)
        cycle = f'  cycle {row["cycle"]}' if row['cycle'] else ''
        cv2.putText(image, f'{i / fps:6.2f}s{cycle}  squeeze {squeeze[i]:5.1f} Nm', (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
        label = row['phase'] + (f'  box {box}' if row['phase'] == 'TRANSPORT' and box is not None else '')
        cv2.putText(image, label, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, .7, bgr(PHASES[row['phase']]), 2)
        # 놓은 뒤에는 그 사이클의 결과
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
