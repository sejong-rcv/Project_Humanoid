"""Offline fusion replay: relative tactile drop AND same-box bilateral separation."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fusion_visual_tracks import VisualTracker
from tactile_visual_fusion import FusionObserver, align_tactile

ROOT = Path(__file__).resolve().parent
LABELS = dict(NO_CONFIRMED_GRASP='확인된 파지 없음', GRASP_PENDING='파지 확인 중',
              GRASPED_CANDIDATE='파지 후보 · 영상+택타일', RELEASED_CANDIDATE='릴리즈 후보 · 영상+택타일',
              RELEASE_PENDING_VISUAL='신호 감소 확인 · 손 분리 대기', RELEASE_PENDING='릴리즈 확인 중',
              RELEASE_PENDING_TACTILE='손 분리 확인 · 신호 감소 대기', PARTIAL_RELEASE_CANDIDATE='부분 해제 후보',
              UNKNOWN_VISUAL='영상 추적 불확실', UNKNOWN_TACTILE='택타일 관측 불확실',
              TRACK_LOST_UNRESOLVED='대상 추적 소실 · 릴리즈 미확정', HOLD_OR_RELEASE_UNCERTAIN='파지/해제 판별 보류')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    cache = ROOT / 'dart_tactile_recording_v1'
    visual_source = json.loads((cache / 'report.json').read_text())
    tactile_path = ROOT / 'tactile_probe_v2/report.json'
    tactile_report = json.loads(tactile_path.read_text()); tactile_rows = tactile_report['rows']
    assert visual_source['dataset_revision'] == tactile_report['revision']
    video = Path(visual_source['video'])
    with video.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest() == visual_source['video_sha256']
    tracker = VisualTracker()
    observers = {ratio:FusionObserver(ratio) for ratio in [.3,.4,.5]}
    variants = {ratio:[] for ratio in observers}
    records = []
    cap = cv2.VideoCapture(str(video))
    writer = cv2.VideoWriter(str(out / 'fusion_raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640,660))
    assert cap.isOpened() and writer.isOpened()
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font, small = ImageFont.truetype(font_path,21), ImageFont.truetype(font_path,15)
    mask_dir = out / 'masks'; mask_dir.mkdir()
    previous_state = None
    for frame in visual_source['frames']:
        det = json.loads((cache / f'{frame:05d}_detections.json').read_text())
        with np.load(cache / f'{frame:05d}_masks.npz') as data:
            masks = data['masks'].astype(bool)
        observation = tracker.step(det, masks)
        time_s = tactile_rows[frame]['head_receive_time_s']
        tactile = align_tactile(tactile_rows, time_s)
        for ratio, observer in observers.items():
            variants[ratio].append(observer.step(time_s, observation['candidates'], tactile))
        fused = variants[.4][-1]
        current = next((c for c in observation['candidates'] if c['id'] == fused['target_id']), None)
        record = dict(frame=frame, video_seconds=frame/30, image_receive_time_s=time_s,
                      tactile=tactile, visual=observation, **fused, label=LABELS[fused['state']],
                      current_zone='UNKNOWN', destination_zone='ROLLTAINER',
                      destination_source='task_config_not_verified_for_each_cycle')
        # Downstream-compatible observer evidence; no zone/transport/place labels invented.
        record['held_id'] = fused['target_id'] if fused['state']=='GRASPED_CANDIDATE' else None
        record['release'] = dict(event='FUSED_RELEASE_CANDIDATE' if fused['event']=='FUSED_RELEASE_CANDIDATE' else None,
                                 state=fused['state'], target=fused['target_id'], task_done=False)
        records.append(record)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame); ok,bgr = cap.read(); assert ok
        hand_mask = np.zeros((480,640),bool)
        for hand in observation['hands']:
            track = tracker.tracks[hand]
            if track['age']==0: hand_mask |= track['mask']
        target = tracker.tracks.get(fused['target_id'])
        target_mask = target['mask'] if target is not None and target['age']==0 else np.zeros((480,640),bool)
        np.savez_compressed(mask_dir / f'{frame:05d}.npz', hands=hand_mask, target=target_mask)
        for mask,color in [(hand_mask,(210,80,230)),(target_mask,(80,220,70))]:
            bgr[mask] = (.65*bgr[mask]+.35*np.asarray(color)).astype(np.uint8)
            contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(bgr,contours,-1,color,1)
        canvas = Image.new('RGB',(640,660),(15,21,29)); draw=ImageDraw.Draw(canvas)
        draw.text((8,3),f'{frame/30:.2f}s | {record["label"]}',font=font,fill=(255,225,130))
        draw.text((8,33),f'박스 ID {fused["target_id"]} / 손 ID {fused["hand_ids"]} | 구역 미판정',font=small,fill='white')
        ratios = fused['ratios']; ratio_text = '-' if ratios is None else f'L {ratios[0]:.2f} / R {ratios[1]:.2f}'
        draw.text((8,57),'파지 기준 대비 신호 비율: '+ratio_text+'  (양손 ≤0.40)',font=small,fill='white')
        gap_text = '-' if current is None else f'{current["gaps"][0]:.1f}, {current["gaps"][1]:.1f}px / 기준 {max(6,.05*current["width"]):.1f}px'
        draw.text((8,81),'손-박스 간격: '+gap_text,font=small,fill='white')
        age_text = ' / '.join(f'{s}: {tactile[s].get("age_s",float("nan"))*1000:.0f}ms' for s in ['left','right'])
        draw.text((8,105),'영상 수신 이전 택타일 사용: '+age_text,font=small,fill=(190,200,220))
        draw.text((8,129),'UNREVIEWED · task_done=false · 목적지/지지/낙하 미검증',font=small,fill=(220,175,175))
        if fused['event']:
            draw.text((8,153),fused['event'],font=small,fill=(120,230,160))
        canvas.paste(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)),(0,180))
        rendered = cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR); writer.write(rendered)
        if fused['event'] or (previous_state != fused['state'] and frame % 3 == 0) or frame==1140:
            cv2.imwrite(str(out / f'frame_{frame:05d}.jpg'),rendered)
        previous_state = fused['state']
        if len(records)%100==0: print('FUSION',len(records),frame/30,fused['state'],flush=True)
    cap.release(); writer.release()
    events = [{k:r[k] for k in ['frame','video_seconds','event','target_id','hand_ids','ratios','drop_since_s',
                                'visual_separation_since_s','confirmed_at_s']} for r in records if r['event']]
    sensitivity = []
    for ratio, results in variants.items():
        sensitivity.append(dict(drop_ratio=ratio, events=[dict(frame=visual_source['frames'][i], event=r['event'])
                                                        for i,r in enumerate(results) if r['event']]))
    report = dict(dataset=tactile_report['dataset'], revision=tactile_report['revision'],
                  review_status='UNREVIEWED', training_eligible=False, authority='NONE', task_done=False,
                  events=events, frames=records, sensitivity=sensitivity, state_counts=dict(Counter(r['state'] for r in records)),
                  rules=dict(grasp='same box+hand IDs, fresh facing band, gaps <=10px, both tactile ON, 3 video samples',
                             relative_reference='max of causal rolling-5-sample medians during visually close bilateral ON; min .025',
                             release='both signal/reference <=.4 for .2s AND both gaps >=max(6px,.05*box_width) for .2s',
                             alignment='latest tactile receive time <= image receive time, max age .1s; no future nearest-neighbor',
                             identity_loss='unresolved after 1s; never swap to another box to complete release'),
                  limitations=['Receive-time alignment is not calibrated acquisition-time synchronization.',
                               'Same-recording prototype. No ground-truth accuracy evaluation.',
                               'No new zone inference or destination placement verification; no VLA stop output.',
                               'Visual identity uses bbox association, which can switch or fragment under occlusion.',
                               'Relative unloading alone can be grip relaxation; both visual separation and tactile drop are required.'])
    (out / 'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with (out / 'events.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer_csv=csv.DictWriter(stream,fieldnames=['frame','video_seconds','event','target_id','review_status'])
        writer_csv.writeheader()
        for e in events: writer_csv.writerow({**{k:e[k] for k in ['frame','video_seconds','event','target_id']},'review_status':'UNREVIEWED'})
    paths=[tactile_path,cache/'report.json',Path(__file__),ROOT/'tactile_visual_fusion.py',ROOT/'fusion_visual_tracks.py']
    provenance=dict(inputs_and_code=[])
    for path in paths:
        with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        provenance['inputs_and_code'].append(dict(path=str(path),sha256=digest))
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    subprocess.run(['ffmpeg','-v','error','-n','-i',str(out/'fusion_raw.mp4'),'-c:v','libx264',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(out/'preview.mp4')],check=True)
    print(json.dumps(dict(events=events,state_counts=report['state_counts'],sensitivity=sensitivity),indent=2))


if __name__ == '__main__': main()
