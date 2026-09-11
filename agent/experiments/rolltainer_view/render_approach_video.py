"""Reconstruct corrected observer records and render the full approach-label video."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2

from logistics_cycle import CycleObserver


def sha256(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();root=args.data_root.resolve();out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    v5_path=root/'logistics_cycle_v5/report.json'
    fusion_path=root/'tactile_visual_fusion_v3/report.json'
    v5=json.loads(v5_path.read_text());fusion=json.loads(fusion_path.read_text())
    assert len(v5['frames'])==len(fusion['frames'])==970
    observer=CycleObserver();records=[]
    for frozen,raw in zip(v5['frames'],fusion['frames']):
        assert frozen['frame']==raw['frame']
        target=raw.get('target_id')
        visible=any(c.get('id')==target and c.get('fresh') for c in (raw.get('visual') or {}).get('candidates',[]))
        row=dict(seconds=frozen['image_receive_time_s'],event=raw.get('event'),target_id=target,
                 state=raw.get('state'),poses=(frozen.get('pose_alignment') or {}).get('poses'),
                 target_visible=visible,hold_supported=frozen.get('hold_supported',False),
                 near_box=frozen.get('near_box',False),background_tracking=frozen.get('background_tracking') or {},
                 current_zone=frozen.get('current_zone','UNKNOWN'),transport_motion=frozen.get('transport_motion'),
                 destination_tracking=frozen.get('destination_tracking'),lift_evidence=frozen.get('lift_evidence'))
        records.append(dict(frozen,**observer.step(row)))
    observer.archive()
    phase_counts=dict(Counter(r['phase'] for r in records))
    expected_phase={'APPROACH':120,'CHECK_GRASP':433,'TRANSPORT_PENDING_LIFT':79,
                    'CHECK_RELEASE':73,'RETURN_HOME':265}
    assert phase_counts==expected_phase
    events=[];segments=[]
    for record in records:
        for transition in record['transitions']:
            events.append(dict(frame=record['frame'],video_seconds=record['video_seconds'],event=transition,
                               phase=record['phase'],cycle_id=record['cycle_id'],target_id=record['target_id']))
        key=(record['phase'],record['cycle_id'],record['evidence_status'])
        if not segments or key!=segments[-1]['key']:
            segments.append(dict(key=key,start_seconds=record['video_seconds'],end_seconds=record['video_seconds']+.1,
                                 phase=record['phase'],label=record['label'],cycle_id=record['cycle_id'],
                                 evidence_status=record['evidence_status'],review_status='UNREVIEWED'))
        else:segments[-1]['end_seconds']=record['video_seconds']+.1
    for segment in segments:segment.pop('key')
    corrected=dict(v5,frames=records,cycles=observer.archived,events=events,segments=segments,
                   phase_counts=phase_counts,
                   corrected_observer='immediate valid PALLET reference recognition; latched until grasp')
    corrected_path=out/'corrected_observer_report.json'
    corrected_path.write_text(json.dumps(corrected,ensure_ascii=False,indent=2))
    render_dir=out/'render'
    replay=Path(__file__).with_name('task_state_replay.py')
    subprocess.run([str(Path(__import__('sys').executable)),str(replay),'--out',str(render_dir),
                    '--source-report',str(corrected_path),'--data-root',str(root)],check=True)
    rendered=json.loads((render_dir/'report.json').read_text())
    expected_task={'UNRESOLVED':44,'MOVE_TO_PALLET':36,'CHECK_GRASP':433,'TRANSPORT':79,
                   'CHECK_RELEASE':73,'RETURN_HOME':265,'APPROACH':40}
    assert rendered['task_state_counts']==expected_task and len(rendered['frames'])==970
    full=out/'approach_full_97s.mp4';shutil.copy2(render_dir/'preview.mp4',full)
    clip=out/'approach_highlight_35_43s.mp4'
    subprocess.run(['ffmpeg','-v','error','-n','-ss','35','-i',str(full),'-t','8',
                    '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',str(clip)],check=True)
    cap=cv2.VideoCapture(str(full));assert cap.isOpened()
    stills=[]
    for seconds,name in [(37.7,'before_37_7s.png'),(37.8,'after_37_8s.png')]:
        cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,frame=cap.read();assert ok
        path=out/name;assert cv2.imwrite(str(path),frame);stills.append(path)
    cap.release()
    metadata={}
    for path in [full,clip]:
        probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                              'stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration',
                              '-of','json',str(path)],check=True,text=True,capture_output=True)
        metadata[path.name]=json.loads(probe.stdout)['streams'][0]
    inputs=[v5_path,fusion_path,root/'zone_tactile_v2/report.json',
            root/'tactile_visual_fusion_v3/preview.mp4',Path(__file__),replay,
            Path(__file__).with_name('logistics_cycle.py'),Path(__file__).with_name('task_state_labels.py')]
    summary=dict(status='DONE',frames=970,task_state_counts=expected_task,phase_counts=phase_counts,
                 outputs={p.name:dict(path=str(p),sha256=sha256(p)) for p in [full,clip,*stills]},
                 video_metadata=metadata,provenance=[dict(path=str(p),sha256=sha256(p)) for p in inputs],
                 limitations=['Frozen CPU replay only; no new recognition or physical-success evidence.'])
    (out/'execution-report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
