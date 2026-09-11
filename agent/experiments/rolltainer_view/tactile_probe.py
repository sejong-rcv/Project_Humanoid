"""Pinned, offline tactile noise probe. Does not modify logistics/human labels."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from tactile_contact import calibrate, ContactObserver, BilateralObserver

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'umi_tactile_dataset'
REPO = 'kimyg119/UMI_test_v1_20260910_173715'
REVISION = 'a93878fbd7f3f4ca2c7028da88be51a10b49ffba'
CALIBRATION_END = 120
LABELS = {'BILATERAL_CONTACT': '양손 접촉 후보', 'BOTH_LOW': '양손 저신호 · 비접촉 후보',
          'PARTIAL_SEPARATION': '한 손 해제 후보', 'UNCERTAIN': '판별 보류 · 잔류/중간 신호',
          'UNKNOWN': '관측 불충분', 'CALIBRATION': '초기 무접촉 기준 수집'}


def analyze(data, scale=1.):
    raw = {side: np.stack(data[f'observation.tactile_{side}_raw']) for side in ['left', 'right']}
    times = {side: np.asarray(data[f'observation.tactile_{side}_receive_time_s'].tolist()).ravel()
             for side in raw}
    bundle = np.asarray(data['observation.sensor_bundle_time_s'].tolist()).ravel()
    head = np.asarray(data['observation.head_cam_receive_time_s'].tolist()).ravel()
    calibrations = {side: calibrate(x[:CALIBRATION_END]) for side, x in raw.items()}
    for c in calibrations.values():
        for key in ['active_fraction_on', 'active_fraction_off', 'clipped_energy_on', 'clipped_energy_off']:
            c[key] *= scale
    observers = {side: ContactObserver(c) for side, c in calibrations.items()}
    bilateral = BilateralObserver()
    rows = []
    for i in range(len(data)):
        sides = {}
        for side in raw:
            x = raw[side][i]
            fresh = 0 <= bundle[i] - times[side][i] <= .1
            sides[side] = (observers[side].step(x if fresh else np.full(384, np.nan), float(times[side][i]))
                           if i >= CALIBRATION_END else dict(state='CALIBRATION', event=None,
                           active_fraction=None, clipped_energy=None, candidate_since_s=None, confirmed_at_s=None))
            sides[side]['receive_time_s'] = float(times[side][i])
            sides[side]['raw_mean'] = float(x.mean())
            sides[side]['raw_max'] = float(x.max())
        result = bilateral.step(sides['left']['state'], sides['right']['state'])
        if i < CALIBRATION_END:
            result = dict(state='CALIBRATION', event=None, cycle_armed=False)
        rows.append(dict(frame=i, video_seconds=i / 30, bundle_time_s=float(bundle[i]),
                         head_receive_time_s=float(head[i]), **sides, **result,
                         label=LABELS[result['state']], review_status='UNREVIEWED',
                         training_eligible=False, task_done=False, authority='NONE'))
    return calibrations, rows


def timeline(out, calibrations, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(13, 6), sharex=True, constrained_layout=True)
    time = [r['video_seconds'] for r in rows]
    for side, color in [('left', '#2563eb'), ('right', '#d97706')]:
        axes[0].plot(time, [r[side]['raw_mean'] for r in rows], color=color, alpha=.3, lw=.6, label=side + ' raw mean')
        axes[0].plot(time, [r[side]['clipped_energy'] for r in rows], color=color, lw=1, label=side + ' corrected capped mean')
        axes[1].plot(time, [r[side]['active_fraction'] for r in rows], color=color, lw=1, label=side + ' active fraction')
    for index, metric in [(0, 'clipped_energy'), (1, 'active_fraction')]:
        for suffix, style in [('on', '--'), ('off', ':')]:
            for side, color in [('left', '#2563eb'), ('right', '#d97706')]:
                axes[index].axhline(calibrations[side][metric + '_' + suffix], color=color, ls=style, lw=.7, label=side + ' ' + suffix.upper())
        axes[index].legend(loc='upper right', ncol=2, fontsize=7)
        axes[index].grid(alpha=.15)
    axes[0].set(title='Raw signal versus causal median / baseline-corrected capped energy', ylabel='Mean normalized value (0-1)')
    axes[1].set(title='Fraction of usable channels above their noise threshold', ylabel='Active fraction (0-1)')
    codes = {'UNKNOWN': 0, 'CALIBRATION': 0, 'UNCERTAIN': 1, 'BOTH_LOW': 2,
             'PARTIAL_SEPARATION': 3, 'BILATERAL_CONTACT': 4}
    axes[2].step(time, [codes[r['state']] for r in rows], where='post', color='#334155')
    axes[2].set(yticks=list(range(5)), yticklabels=['Unknown/cal.', 'Uncertain', 'Both low', 'Partial', 'Both contact'],
                xlabel='Video frame time (s); not sensor wall-clock duration', title='Conservative bilateral candidate state; no task success decision')
    for axis in axes:
        axis.axvspan(0, 4, color='gray', alpha=.15)
    fig.suptitle(REPO + ' | episode 0 | full 96.97 s video | UNREVIEWED', fontsize=10)
    fig.savefig(out / 'timeline.png', dpi=140)
    plt.close(fig)


def render(out, calibrations, rows):
    keys = ['head_cam', 'tactile_left_heatmap', 'tactile_right_heatmap']
    caps = {k: cv2.VideoCapture(str(DATA / f'videos/observation.images.{k}/chunk-000/file-000.mp4')) for k in keys}
    assert all(c.isOpened() for c in caps.values())
    writer = cv2.VideoWriter(str(out / 'preview_raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 760))
    assert writer.isOpened()
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font = ImageFont.truetype(font_path, 21)
    small = ImageFont.truetype(font_path, 15)
    event_frames = [r['frame'] for r in rows if r['event']]
    selected = set(event_frames + [0, 60, 120, 1140])
    for i, row in enumerate(rows):
        images = {}
        for key, cap in caps.items():
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f'Missing {key} frame {i}')
            if i % 3 == 0 or i in selected:
                images[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not images:
            continue
        canvas = Image.new('RGB', (640, 760), (16, 22, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 4), f'{i / 30:.2f}s | {row["label"]}', font=font, fill=(255, 220, 120))
        draw.text((10, 34), '택타일 단독 후보 · 박스/구역 미결합 · UNREVIEWED', font=small, fill='white')
        for j, side in enumerate(['left', 'right']):
            s = row[side]; value = s['active_fraction']; energy = s['clipped_energy']
            text = f'{side}: {s["state"]}'
            if value is not None:
                text += f'  활성 {100 * value:.1f}% / 신호 {energy:.3f}'
            draw.text((10, 59 + j * 23), text, font=small, fill=(210, 220, 240))
        draw.text((10, 108), 'ON 150ms / OFF 250ms 지속 · 좌우별 기준 적용 · 중간값은 판별 보류', font=small, fill=(180, 190, 210))
        canvas.paste(Image.fromarray(images['head_cam']), (0, 140))
        canvas.paste(Image.fromarray(images['tactile_left_heatmap']), (0, 640))
        canvas.paste(Image.fromarray(images['tactile_right_heatmap']), (320, 640))
        draw.text((8, 620), 'LEFT: 저장된 heatmap', font=small, fill='white')
        draw.text((328, 620), 'RIGHT: 저장된 heatmap', font=small, fill='white')
        bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        if i % 3 == 0:
            writer.write(bgr)
        if i in selected:
            cv2.imwrite(str(out / f'frame_{i:05d}.jpg'), bgr)
    for cap in caps.values():
        cap.release()
    writer.release()
    subprocess.run(['ffmpeg', '-v', 'error', '-n', '-i', str(out / 'preview_raw.mp4'), '-c:v',
                    'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'preview.mp4')], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    path = DATA / 'data/chunk-000/file-000.parquet'
    data = pd.read_parquet(path)
    assert data['episode_index'].nunique() == 1 and data['episode_index'].iloc[0] == 0
    assert np.array_equal(data['frame_index'].to_numpy(), np.arange(len(data)))
    calibrations, rows = analyze(data)
    sensitivity = []
    for scale in [.8, 1., 1.2]:
        _, variants = analyze(data, scale)
        sensitivity.append(dict(scale=scale, events=[{k:r[k] for k in ['frame', 'video_seconds', 'event']} for r in variants if r['event']],
                                state_counts=dict(Counter(r['state'] for r in variants))))
    events = [{k:r[k] for k in ['frame', 'video_seconds', 'bundle_time_s', 'event']} for r in rows if r['event']]
    report = dict(dataset=REPO, revision=REVISION, authority='NONE', task_done=False,
                  review_status='UNREVIEWED', training_eligible=False, prototype=True,
                  calibration_frames=[0, CALIBRATION_END],
                  calibration_review='Assistant inspected RGB samples at 0, 2, 4 s: hands visibly away from boxes. Not sensor ground truth.',
                  processing='Fixed initial calibration, causal per-channel median(3), baseline/MAD, capped energy + active area, sustained ON/OFF, explicit uncertain band.',
                  calibrations=calibrations, events=events, sensitivity=sensitivity,
                  state_counts=dict(Counter(r['state'] for r in rows)), rows=rows,
                  timing='Frames joined by dataset row. Dwell uses each tactile receive timestamp; video time is frame/30. Receive times do not establish acquisition synchronization.',
                  limitations=['No DART identity or BootsTAP zone inference has run on this new recording.',
                               'No calibrated force units or slip/support verification.',
                               'Residual glove pressure can resemble object contact. Mid-band is uncertain.',
                               'Sustained zero-valued sensor dropout without a health flag is not distinguishable from low signal.',
                               'Threshold floors are heuristic; initial baseline and all validation are from the same recording.'])
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (out / 'events.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=['frame', 'video_seconds', 'bundle_time_s', 'event', 'review_status'])
        writer.writeheader()
        for event in events:
            writer.writerow(dict(**event, review_status='UNREVIEWED'))
    files = [path, DATA / 'meta/info.json', Path(__file__), ROOT / 'tactile_contact.py', ROOT / 'test_tactile_contact.py']
    files += list((DATA / 'videos').glob('*/chunk-000/file-000.mp4'))
    provenance = dict(dataset=REPO, revision=REVISION, files=[dict(path=str(p), sha256=hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()) for p in files])
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    timeline(out, calibrations, rows)
    render(out, calibrations, rows)
    print(json.dumps(dict(out=str(out), events=events, state_counts=report['state_counts'],
                          sensitivity=[dict(scale=s['scale'], events=len(s['events'])) for s in sensitivity]), indent=2))


if __name__ == '__main__':
    main()
