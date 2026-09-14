"""Task-state preview with startup intent; preserve original observer evidence."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from task_state_labels import TaskStateInference,empty_hands_confirmed
from pallet_stability import join_zone_evidence
from tracking_panel import tracking_summary
from zone_assignment import ZoneAssignment,POLICY as ZONE_ASSIGNMENT_POLICY
from background_motion import BackgroundMotion
from task_transport_inference import TaskTransportInference,apply_effective_phase

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--source-report',type=Path,help='Explicit observer report to label and render')
    parser.add_argument('--data-root',type=Path,default=ROOT,help='Directory containing frozen fusion and zone inputs')
    parser.add_argument('--assigned-zone-policy',action='store_true',help='Use causal binary task/point zone assignment')
    parser.add_argument('--motion-transport-inference',action='store_true',help='Use causal background motion and PALLET visibility transport inference')
    parser.add_argument('--initial-empty-hands',action='store_true',
                        help='Explicit empty-hand start assumption; not sensor verification')
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    data_root=args.data_root.resolve()
    source=args.source_report.resolve() if args.source_report else data_root/'logistics_cycle_v5/report.json'
    report=json.loads(source.read_text())
    zone_path=data_root/'zone_tactile_v2/report.json'
    zone_report=json.loads(zone_path.read_text())
    zones=join_zone_evidence(report,zone_report)
    fusion_path=data_root/'tactile_visual_fusion_v3/report.json'
    fusion=join_zone_evidence(report,json.loads(fusion_path.read_text()))
    video=data_root/'tactile_visual_fusion_v3/preview.mp4'
    cap=cv2.VideoCapture(str(video))
    writer=cv2.VideoWriter(str(out/'task_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,700))
    assert cap.isOpened() and writer.isOpened()
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24)
    time_font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',17)
    small=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',15)
    inference=TaskStateInference(initial_empty_hands=args.initial_empty_hands);records=[];segments=[]
    zone_assignment=ZoneAssignment() if args.assigned_zone_policy else None
    motion_observer=BackgroundMotion() if args.motion_transport_inference else None
    transport_inference=TaskTransportInference() if args.motion_transport_inference else None
    for index,original in enumerate(report['frames']):
        assert original['frame']==index*3
        zone=zones.get(original['frame'],{})
        raw_zone=original.get('current_zone','UNKNOWN')
        if motion_observer:
            background_motion=motion_observer.step(original['image_receive_time_s'],zone.get('banks',[]))
            fusion_row=fusion.get(original['frame'],{})
            transport=transport_inference.step(original,background_motion,zone.get('banks',[]),fusion_row)
            effective=apply_effective_phase(original,transport)
        else:
            background_motion=None;transport=None;effective=original
        if zone_assignment:
            zone_effective=(dict(effective,phase='RETURN_HOME')
                            if transport and transport.get('approach_entered_now') else effective)
            assignment=zone_assignment.step(zone_effective,zone.get('banks',[]))
            inference_row=dict(effective,current_zone=assignment['assigned_zone'],
                               raw_observed_zone=raw_zone,zone_assignment_trusted=True,
                               zone_assignment_source=assignment['assignment_source'])
        else:
            assignment=None;inference_row=effective
        empty=empty_hands_confirmed(fusion.get(original['frame'],{}))
        task=inference.step(dict(inference_row,empty_hands_confirmed=empty))
        if transport and transport.get('release_priority_source')=='RECOVERED_VISUAL_SEPARATION':
            task['task_label']='릴리즈 확인 중'
        # Preserve the original phase, uncertainty, missing lift and release assessment.
        row=dict(original,**{k:v for k,v in task.items() if k!='release_assessment'})
        if assignment:row.update(assignment)
        if transport:row.update(transport,background_motion=background_motion,raw_phase=original.get('phase'),operational_phase=effective.get('phase'))
        row['initial_empty_hands_evidence']=empty
        panels=tracking_summary(row['frame'],zone_report['references'],zone.get('banks',[]))
        row['tracking_panel']=panels
        records.append(row)
        key=(task['task_state'],task['task_label'],row['cycle_id'])
        changed=not segments or segments[-1]['key']!=key
        if changed:
            segments.append(dict(key=key,start_seconds=row['video_seconds'],end_seconds=row['video_seconds']+.1,
                                 task_state=task['task_state'],label=task['task_label'],cycle_id=row['cycle_id'],
                                 review_status='UNREVIEWED'))
        else:segments[-1]['end_seconds']=row['video_seconds']+.1
        ok,bgr=cap.read();assert ok
        canvas=Image.new('RGB',(640,700),(15,21,29));draw=ImageDraw.Draw(canvas)
        draw.text((12,6),task['task_label'],font=font,fill=(245,235,205))
        text=f'{row["video_seconds"]:.1f}s'
        width=draw.textlength(text,font=time_font)
        draw.text((628-width,13),text,font=time_font,fill=(190,200,215))
        names=['초기 이동','접근','파지 확인','이송','릴리즈','홈 복귀']
        phases=['MOVE_TO_PALLET','APPROACH','CHECK_GRASP','TRANSPORT','CHECK_RELEASE','RETURN_HOME']
        for i,(name,phase) in enumerate(zip(names,phases)):
            x=8+i*105
            draw.rounded_rectangle((x,43,x+98,72),radius=4,fill=(58,116,159) if task['task_state']==phase else (39,48,61))
            draw.text((x+8,45),name,font=small,fill='white')
        basis='이력 기반 추론'
        if task['task_state']=='MOVE_TO_PALLET':
            basis='빈손 시작 조건' if task['initial_empty_source']=='declared_start_condition' else '빈손 관측 + 작업 규칙'
        elif task['task_state_source']=='initial_empty_unconfirmed':basis='초기 빈손 확인 대기'
        zone_source={'TASK_ORDER':'작업 순서','SCORE_COMPARISON':'점수 비교'}.get(row.get('assignment_source'),basis)
        draw.text((8,77),f'관측 구역: {row["observed_zone"]} · {zone_source}',font=small,fill=(190,200,220))
        grasp='유지' if row.get('grasp_history_resolved') and not row['release_confirmed_candidate'] else '미확정/해제'
        release='확인' if row['release_confirmed_candidate'] else '미확인'
        draw.text((8,100),f'파지 {grasp} · 들어올림 {row["lift_status"]} · 릴리즈 {release} · 박스 {row["target_id"]}',font=small,fill='white')
        for i,(z,name,color) in enumerate([('PALLET','● 팔레트',(80,210,255)),('ROLLTAINER','▲ 롤테이너',(100,230,125))]):
            p=panels[z]
            if p['status']=='NOT_ENROLLED':detail=f'기준 등록 전 ({p["reference_seconds"]:.1f}초부터)'
            elif p['status']=='TRACK_UNAVAILABLE':detail='등록 후 추적 정보 없음'
            else:detail=f'전체 {p["tracked"]} · 관측 {p["visible"]} · 기하 일치 {p["inliers"]}'
            draw.text((8,124+i*23),f'{name}: {detail}',font=small,fill=color)
        speed=row.get('transport_motion',{}).get('horizontal_speed_px_s')
        motion='미확정' if speed is None else f'{speed:+.0f}px/s'
        if assignment:
            p='-' if row['pallet_score'] is None else row['pallet_score'];r='-' if row['rolltainer_score'] is None else row['rolltainer_score']
            detail=f'일치점 P {p} · R {r} · 차 {row["score_delta"] if row["score_delta"] is not None else "-"}'
        else:
            pallet_reference='인식' if row.get('initial_pallet_arrived_candidate') or row.get('home_confirmed_candidate') else '미인식'
            detail=f'팔레트 기준 {pallet_reference}'
        draw.text((8,172),f'수평 이동 {motion} · {detail} · 롤 도착 {row["destination_arrived_candidate"]}',font=small,fill=(190,200,220))
        if background_motion:
            status={'MOVING':'움직임','STATIC':'정지','UNAVAILABLE':'측정불가'}[background_motion['status']]
            speed='-' if background_motion['median_speed_px_s'] is None else f'{background_motion["median_speed_px_s"]:.1f}px/s'
            fraction='-' if background_motion['moving_fraction'] is None else f'{background_motion["moving_fraction"]:.0%}'
            usable='-' if row['pallet_usable_points'] is None else row['pallet_usable_points'];n0=row['initial_pallet_points'] or '-'
            trigger={'BACKGROUND_NON_STATIC':'배경 움직임','PALLET_VISIBLE_20_PERCENT':'PALLET 20%'}.get(row['trigger_source'],'-')
            motion_text=f'배경 {status} {speed}/{fraction} · PALLET {usable}/{n0} · {trigger}'
        else:motion_text='회색: 기하 불일치 · 가림/마스크 내부 점은 숨김 · 관측 전용'
        draw.text((8,196),motion_text,font=small,fill=(160,170,190))
        scene=bgr[-480:].copy()
        for bank in zone.get('banks',[]):
            inliers=set(bank['inlier_ids'])
            for i,(point,visible) in enumerate(zip(bank['xy'],bank['usable'])):
                if not visible:continue
                p=np.rint(point).astype(int)
                color=((255,210,80) if bank['zone']=='PALLET' else (125,230,100)) if i in inliers else (145,145,145)
                if bank['zone']=='PALLET':cv2.circle(scene,tuple(p),3,color,-1)
                else:cv2.polylines(scene,[np.array([p+[0,-4],p+[-4,3],p+[4,3]])],True,color,1)
        canvas.paste(Image.fromarray(cv2.cvtColor(scene,cv2.COLOR_BGR2RGB)),(0,220))
        rendered=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR);writer.write(rendered)
        if changed or row['frame'] in [0,210,507,510,513,840]:cv2.imwrite(str(out/f'frame_{row["frame"]:05d}.jpg'),rendered)
    cap.release();writer.release()
    for segment in segments:segment.pop('key')
    report.update(frames=records,task_segments=segments,task_state_counts=dict(Counter(r['task_state'] for r in records)),
                  assigned_zone_counts=dict(Counter(r['observed_zone'] for r in records)),
                  operational_transport_counts=dict(Counter(bool(r.get('inferred_transport')) for r in records)),
                  task_view=dict(source_report=str(source),method='causal observer history -> separate inferred task labels',
                                 visible_fields=['task_label','video_seconds','stage_strip','hand_and_target_masks',
                                                 'both_zone_point_banks','enrollment_and_track_counts','observed_zone',
                                                 'grasp_lift_release_status','box_id','motion_and_stability'],
                                 zone_report=str(zone_path),
                                 initial_empty_hands_declared=args.initial_empty_hands,
                                 initial_empty_evidence_report=str(fusion_path),
                                 reference_preregistration_implemented=False,
                                 assigned_zone_policy=ZONE_ASSIGNMENT_POLICY if args.assigned_zone_policy else None,
                                 motion_transport_inference=args.motion_transport_inference,
                                 unknown_zone_is_not_a_task_state=True,physical_verification_unchanged=True,
                                 exceptions_visible=['release_location_unresolved','wrong_zone_release_candidate']))
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with (out/'task_segments.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        csvwriter=csv.DictWriter(stream,fieldnames=list(segments[0]));csvwriter.writeheader();csvwriter.writerows(segments)
    provenance=[]
    for path in [source,video,zone_path,fusion_path,Path(__file__),ROOT/'task_state_labels.py',ROOT/'tracking_panel.py',ROOT/'pallet_stability.py']:
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        provenance.append(dict(path=str(path),sha256=digest))
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    subprocess.run(['ffmpeg','-v','error','-n','-i',str(out/'task_raw.mp4'),'-c:v','libx264','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(out/'preview.mp4')],check=True)
    print(json.dumps(dict(frames=len(records),task_state_counts=report['task_state_counts'],segments=len(segments)),ensure_ascii=False))


if __name__=='__main__':main()
