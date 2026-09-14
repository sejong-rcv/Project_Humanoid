"""Replay existing frozen-model scores; no new inference or stop labels."""
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
CAMS = ['head_cam', 'left_cam', 'right_cam']


def main():
    df = pd.read_csv(OUT / 'progress.csv')
    episodes = pd.read_parquet(ROOT / 'data/meta/episodes/chunk-000/file-000.parquet')
    metrics = []
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), layout='constrained', sharey=True)
    for col, (ep, end) in enumerate([(0, 10), (2, 6)]):
        for row, cam in enumerate(CAMS):
            part = df[(df.episode == ep) & (df.camera == cam) & (df.t_s <= end)]
            ax = axes[row, col]
            ax.plot(part.t_s, part.mu)
            if ep == 0:
                ax.axvline(6, color='black', ls='--', label='Approved reference')
                ax.legend(fontsize=8)
            ax.set(title=f'Episode {ep} / {cam}', xlabel='Episode-local time (s)', ylabel='Raw progress (mu)', ylim=(-.4, 1.05))
            ax.grid(alpha=.2)
            peak = part.loc[part.mu.idxmax()]
            metrics.append({'episode': ep, 'camera': cam, 'window_end_s': end,
                            'initial_mu': float(part.iloc[0].mu), 'peak_mu': float(peak.mu),
                            'peak_t_s': float(peak.t_s)})
    fig.suptitle('First-motion comparison | same ep0 initial and 6.0 s goal anchors\nNo fine-tuning; ep2 termination time is not labeled; raw score is not stop probability')
    fig.savefig(OUT / 'first_approach_comparison.png', dpi=150)
    plt.close(fig)

    for ep in [1, 2]:
        meta = episodes[episodes.episode_index == ep].iloc[0]
        caps = {}
        for cam in CAMS:
            cap = cv2.VideoCapture(str(ROOT / f'data/videos/observation.images.{cam}/chunk-000/file-000.mp4'))
            offset = round(meta[f'videos/observation.images.{cam}/from_timestamp'] * 30)
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, offset)
            caps[cam] = cap
        refs = {cam: cv2.imread(str(OUT / f'reference_{cam}.jpg')) for cam in CAMS}
        scores = df[df.episode == ep].set_index(['camera', 'frame'])
        path = OUT / f'episode_{ep:03d}_progress_h264.mp4'
        proc = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                                 '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '960x600',
                                 '-r', '10', '-i', '-', '-an', '-c:v', 'libx264',
                                 '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p',
                                 '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        # Head-camera motion context at 0.5 s spacing (ep2) or 1 s (ep1).
        stride = 15 if ep == 2 else 30
        sheet = np.full((4 * 264, 6 * 320, 3), 245, dtype=np.uint8)
        for frame in range(int(meta.length)):
            frames = {}
            for cam, cap in caps.items():
                ok, bgr = cap.read()
                assert ok, (ep, cam, frame)
                frames[cam] = bgr
            if frame % stride == 0 and frame // stride < 24:
                idx = frame // stride
                x, y = (idx % 6) * 320, (idx // 6) * 264
                sheet[y+24:y+264, x:x+320] = cv2.resize(frames['head_cam'], (320, 240))
                cv2.putText(sheet, f'ep{ep} head t={frame/30:.1f}s', (x+5, y+18), cv2.FONT_HERSHEY_SIMPLEX, .5, (20,20,20), 1)
            if frame % 3:
                continue
            canvas = np.full((600, 960, 3), 245, dtype=np.uint8)
            for i, cam in enumerate(CAMS):
                row = scores.loc[(cam, frame)]
                canvas[50:290, i*320:(i+1)*320] = cv2.resize(frames[cam], (320,240))
                canvas[355:595, i*320:(i+1)*320] = cv2.resize(refs[cam], (320,240))
                cv2.putText(canvas, cam, (i*320+8, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (20,20,20), 1)
                cv2.putText(canvas, f'mu={row.mu:.3f} std={row["std"]:.3f}', (i*320+8,315), cv2.FONT_HERSHEY_SIMPLEX, .5, (20,20,20), 1)
            cv2.putText(canvas, f'ep{ep} t={frame/30:.1f}s | lower: approved ep0 6s reference | NOT a stop decision', (10,344), cv2.FONT_HERSHEY_SIMPLEX, .48, (20,20,20), 1)
            proc.stdin.write(canvas.tobytes())
            if frame == (60 if ep == 2 else 120):
                cv2.imwrite(str(OUT / f'episode_{ep:03d}_replay_preview.jpg'), canvas)
        proc.stdin.close()
        assert proc.wait() == 0
        for cap in caps.values():
            cap.release()
        cv2.imwrite(str(OUT / f'episode_{ep:03d}_motion_detail.jpg'), sheet)
        verify = cv2.VideoCapture(str(path))
        count = 0
        while verify.read()[0]:
            count += 1
        verify.release()
        assert count == (int(meta.length) + 2) // 3, (ep, count)
        print(f'episode {ep}: rendered and fully decoded {count} frames', flush=True)

    result = {'reference': {'episode': 0, 't_s': 6.0, 'status': 'user-approved approach termination reference',
                            'confirmation_date': '2026-09-10', 'other_episode_stop_labels': False},
              'source_scores': 'progress.csv (unchanged, no inference rerun)',
              'first_motion_window_metrics': metrics}
    (OUT / 'episode_comparison.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
