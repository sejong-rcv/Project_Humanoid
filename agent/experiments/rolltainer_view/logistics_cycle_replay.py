"""Join frozen fusion evidence to causal EE observations; emit full-cycle drafts."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from logistics_cycle import CycleObserver
from pallet_stability import join_zone_evidence
from yaw_transport import YawMotion, DestinationTracking

ROOT = Path(__file__).resolve().parent


def align_poses(bundle_times, left, right, image_time, max_age=.1):
    index = int(np.searchsorted(bundle_times, image_time, side='right')-1)
    if index < 0:
        return dict(poses=None, sample_index=None, age_s=None)
    age = float(image_time-bundle_times[index])
    poses = [left[index].tolist(), right[index].tolist()] if age <= max_age else None
    return dict(poses=poses, sample_index=index, age_s=age)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--zone-report', type=Path, help='Same-recording zone and background tracking evidence')
    args = parser.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    fusion_dir = ROOT/'tactile_visual_fusion_v3'
    fusion_path = fusion_dir/'report.json'
    source = json.loads(fusion_path.read_text())
    parquet = ROOT/'umi_tactile_dataset/data/chunk-000/file-000.parquet'
    table = pq.read_table(parquet)
    times = np.asarray(table['observation.sensor_bundle_time_s'].to_pylist(), float).ravel()
    assert np.all(np.isfinite(times)) and np.all(np.diff(times)>0)
    left = np.asarray(table['observation.left_ee'].to_pylist(), float)
    right = np.asarray(table['observation.right_ee'].to_pylist(), float)
    zone_report = json.loads(args.zone_report.read_text()) if args.zone_report else None
    zones = join_zone_evidence(source,zone_report) if zone_report else {}
    observer = CycleObserver()
    yaw_observer,destination_observer=YawMotion(),DestinationTracking()
    records, events, segments = [], [], []
    cap = cv2.VideoCapture(str(fusion_dir/'preview.mp4'))
    writer = cv2.VideoWriter(str(out/'cycle_raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640,700))
    assert cap.isOpened() and writer.isOpened()
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font, small = ImageFont.truetype(font_path,22), ImageFont.truetype(font_path,15)
    names = ['접근','파지 확인','이송','릴리즈','홈 복귀']
    phases = ['APPROACH','CHECK_GRASP','TRANSPORT','CHECK_RELEASE','RETURN_HOME']
    for original in source['frames']:
        aligned = align_poses(times,left,right,original['image_receive_time_s'])
        candidates = original['visual']['candidates']
        current = next((c for c in candidates if c['id']==original['target_id'] and c['fresh']),None)
        near = any(c['fresh'] and c['between'] and max(c['gaps'])<=10 for c in candidates)
        strong = all(original['tactile'][s].get('valid') and original['tactile'][s]['state']=='ON' for s in ['left','right'])
        hold = current is not None and current['between'] and max(current['gaps'])<=10 and strong
        zone = zones.get(original['frame'],{})
        background = zone.get('background_tracking',{})
        yaw=yaw_observer.step(original['image_receive_time_s'],zone.get('banks',[]))
        destination=destination_observer.step(original['image_receive_time_s'],zone.get('banks',[]))
        row = dict(seconds=original['image_receive_time_s'], event=original['event'], target_id=original['target_id'],
                   state=original['state'], poses=aligned['poses'], target_visible=current is not None,
                   hold_supported=hold, near_box=near, background_tracking=background,current_zone=zone.get('zone','UNKNOWN'),
                   transport_motion=yaw,destination_tracking=destination,
                   lift_evidence=None)  # Future tracker adapter; never invent a lift from uncalibrated EE axes.
        result = observer.step(row)
        record = dict(frame=original['frame'], video_seconds=original['video_seconds'],
                      image_receive_time_s=original['image_receive_time_s'], fusion_state=original['state'],
                      fusion_event=original['event'], pose_alignment=aligned, background_tracking=background,
                      zone_scores=zone.get('scores'),
                      transport_motion=yaw,destination_tracking=destination,lift_evidence=None,
                      hold_supported=hold, near_box=near, **result)
        records.append(record)
        key = (result['phase'], result['cycle_id'], result['evidence_status'])
        if not segments or key != segments[-1]['key']:
            segments.append(dict(key=key, start_seconds=record['video_seconds'], end_seconds=record['video_seconds']+.1,
                                 phase=result['phase'], label=result['label'], cycle_id=result['cycle_id'],
                                 evidence_status=result['evidence_status'], review_status='UNREVIEWED'))
        else:
            segments[-1]['end_seconds']=record['video_seconds']+.1
        for transition in result['transitions']:
            events.append(dict(frame=record['frame'],video_seconds=record['video_seconds'],event=transition,
                               phase=result['phase'],cycle_id=result['cycle_id'],target_id=result['target_id']))
        ok,bgr=cap.read(); assert ok
        scene=bgr[-480:].copy()
        expected='PALLET' if result['phase'] in ('APPROACH','CHECK_GRASP','RETURN_HOME') else 'ROLLTAINER'
        display_bank=next((b for b in zone.get('banks',[]) if b['zone']==expected),None)
        if display_bank:
            inliers=set(display_bank['inlier_ids'])
            for i,(point,visible) in enumerate(zip(display_bank['xy'],display_bank['usable'])):
                if visible:
                    cv2.circle(scene,tuple(np.rint(point).astype(int)),2,(255,210,0) if i in inliers else (145,145,145),-1)
        canvas=Image.new('RGB',(640,700),(15,21,29)); draw=ImageDraw.Draw(canvas)
        draw.text((8,3),f'{record["video_seconds"]:.1f}s | {result["label"]}',font=font,fill=(255,225,130))
        for i,name in enumerate(names):
            x=8+i*126
            display_phase='TRANSPORT' if result['phase']=='TRANSPORT_PENDING_LIFT' else result['phase']
            color=(58,116,159) if phases[i]==display_phase else (39,48,61)
            draw.rounded_rectangle((x,37,x+119,69),radius=5,fill=color)
            draw.text((x+9,40),name,font=small,fill='white')
        draw.text((8,77),f'사이클 {result["cycle_id"]} / 박스 {result["target_id"]} / 증거 {result["evidence_status"]}',font=small,fill='white')
        speed=yaw['horizontal_speed_px_s'];speed_text='-' if speed is None else f'{speed:+.0f}px/s'
        draw.text((8,102),f'들어올림 {result["lift_status"]} · 수평 이동 {speed_text} · 기준 {yaw["reference_id"]}',font=small,fill='white')
        draw.text((8,127),f'롤 도착 {result["destination_arrived_candidate"]} · 릴리즈 {result["release_confirmed_candidate"]} · 홈 도착 {result["home_confirmed_candidate"]}',font=small,fill=(190,200,220))
        pallet_reference='인식' if result['home_confirmed_candidate'] else '미인식'
        draw.text((8,152),f'구역 {result["current_zone"]} · 팔레트 기준 {pallet_reference} · 점 {background.get("common_points",0)}',font=small,fill=(220,175,175))
        draw.text((8,177),'UNREVIEWED · 관측 전용 · task_done=false · 로봇 제어 없음',font=small,fill=(220,175,175))
        draw.text((8,199),f'표시 포인트: {expected} · {original["label"]}',font=small,fill=(190,200,220))
        canvas.paste(Image.fromarray(cv2.cvtColor(scene,cv2.COLOR_BGR2RGB)),(0,220))
        rendered=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR);writer.write(rendered)
        if result['transitions']: cv2.imwrite(str(out/f'frame_{record["frame"]:05d}.jpg'),rendered)
    cap.release();writer.release()
    observer.archive()
    for segment in segments: segment.pop('key')
    report = dict(dataset=source['dataset'],revision=source['revision'],frames=records,events=events,
                  cycles=observer.archived,segments=segments,phase_counts=dict(Counter(r['phase'] for r in records)),
                  zone_report=str(args.zone_report.resolve()) if args.zone_report else None,
                  review_status='UNREVIEWED',training_eligible=False,authority='NONE',task_done=False,
                  rules=dict(movement='remembered confirmed grasp, no confirmed release + same-reference coherent horizontal background motion for .2s; lift evidence required for confirmed transport',
                             yaw='median |vx| >=50px/s, |vx| >=2*median|vy|, >=75% same sign; >=3 spatially spread common inliers',
                             lift='same target, valid lifted=true, observed after grasp and within .1s; no lift input in this recording replay',
                             destination='expected rolltainer reference >=10 geometric inliers + valid stable tracking for .5s; no continuous zone classification required',
                             return_home='confirmed release then empty-handed PALLET return phase; not inferred from EE displacement',
                             home='confirmed release + empty hands + current PALLET zone + valid present reference -> immediate latched APPROACH',
                             reset='before recognition, unknown zone or missing/invalid reference remains RETURN_HOME; recognized APPROACH latches until grasp',
                             grasp_dedup='same target before confirmed release stays in original cycle',
                             alignment='latest sensor_bundle_time_s <= image receive time, age <=.1s'),
                  limitations=['No lift-tracker input supplied: horizontal movement creates transport candidates only, not confirmed lifted transport.',
                               'Horizontal image flow assumes fixed head and torso yaw; current handheld/ego recording does not validate that hardware constraint.',
                               'Image-flow sign is not calibrated robot yaw direction; route is fixed-task intent.',
                               'EE units and reference frame are unverified; no torso/world-motion correction.',
                               'No per-EE receive timestamp; bundle-time matching is not acquisition synchronization.',
                               'Zone references and pixel stability thresholds are provisional; old recording scores are never reused.',
                               'APPROACH initially is task intent; post-release APPROACH requires current valid PALLET reference recognition and confirmed empty hands.',
                               'RETURN_HOME is the post-release task phase, not independently measured travel direction.',
                               'No shelf support, drop detection, physical success, robot command or VLA termination authority.',
                               'No human ground-truth accuracy measurement; draft output only.'])
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    for name,rows in [('events',events),('segments',segments),('cycles',observer.archived)]:
        with (out/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            csvwriter=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else [])
            csvwriter.writeheader();csvwriter.writerows(rows)
    paths=[fusion_path,parquet,Path(__file__),ROOT/'logistics_cycle.py',fusion_dir/'preview.mp4']
    paths.extend([ROOT/'pallet_stability.py',ROOT/'yaw_transport.py'])
    if args.zone_report: paths.append(args.zone_report.resolve())
    provenance=[]
    for path in paths:
        with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        provenance.append(dict(path=str(path),sha256=digest))
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    subprocess.run(['ffmpeg','-v','error','-n','-i',str(out/'cycle_raw.mp4'),'-c:v','libx264','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(out/'preview.mp4')],check=True)
    print(json.dumps(dict(cycles=report['cycles'],phase_counts=report['phase_counts']),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
