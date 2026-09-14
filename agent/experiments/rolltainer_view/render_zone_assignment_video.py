"""Render causal binary assigned-zone labels over the frozen 970-frame recording."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from logistics_cycle import CycleObserver
from zone_assignment import POLICY


def sha256(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();root=args.data_root.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    v5_path=root/'logistics_cycle_v5/report.json';fusion_path=root/'tactile_visual_fusion_v3/report.json'
    v5=json.loads(v5_path.read_text());fusion=json.loads(fusion_path.read_text());assert len(v5['frames'])==len(fusion['frames'])==970
    observer=CycleObserver();records=[]
    for frozen,raw in zip(v5['frames'],fusion['frames']):
        assert frozen['frame']==raw['frame'];target=raw.get('target_id')
        visible=any(c.get('id')==target and c.get('fresh') for c in (raw.get('visual') or {}).get('candidates',[]))
        row=dict(seconds=frozen['image_receive_time_s'],event=raw.get('event'),target_id=target,state=raw.get('state'),
                 poses=(frozen.get('pose_alignment') or {}).get('poses'),target_visible=visible,
                 hold_supported=frozen.get('hold_supported',False),near_box=frozen.get('near_box',False),
                 background_tracking=frozen.get('background_tracking') or {},current_zone=frozen.get('current_zone','UNKNOWN'),
                 transport_motion=frozen.get('transport_motion'),destination_tracking=frozen.get('destination_tracking'),
                 lift_evidence=frozen.get('lift_evidence'))
        records.append(dict(frozen,**observer.step(row)))
    corrected=dict(v5,frames=records,phase_counts=dict(Counter(r['phase'] for r in records)),
                   corrected_observer='immediate reference approach observer; raw zone retained')
    corrected_path=out/'corrected_observer_report.json';corrected_path.write_text(json.dumps(corrected,ensure_ascii=False,indent=2))
    replay=Path(__file__).with_name('task_state_replay.py');render_dir=out/'render'
    replay_cmd=[sys.executable,str(replay),'--out',str(render_dir),'--source-report',str(corrected_path),
                '--data-root',str(root),'--assigned-zone-policy']
    subprocess.run(replay_cmd,check=True)
    rendered=json.loads((render_dir/'report.json').read_text());frames=rendered['frames'];assert len(frames)==970
    assigned_counts=dict(Counter(r['observed_zone'] for r in frames));assert set(assigned_counts)<={'PALLET','ROLLTAINER'}
    switches=[];previous=None;learned=False;invalid_post_learn=[]
    for row in frames:
        if row.get('learned_now'):learned=True
        zone=row['observed_zone']
        if previous is not None and zone!=previous:
            item=dict(frame=row['frame'],video_seconds=row['video_seconds'],from_zone=previous,to_zone=zone,
                      pallet_score=row['pallet_score'],rolltainer_score=row['rolltainer_score'],
                      score_delta=row['score_delta'],assignment_source=row['assignment_source'],
                      learned_mode=row['learned_mode'],learned_now=row['learned_now'])
            switches.append(item)
            if learned and (row['score_delta'] is None or abs(row['score_delta'])<5):invalid_post_learn.append(item)
        previous=zone
    learning=next((dict(frame=r['frame'],video_seconds=r['video_seconds'],pallet_score=r['pallet_score'],
                        rolltainer_score=r['rolltainer_score'],score_delta=r['score_delta']) for r in frames if r.get('learned_now')),None)
    assert learning is not None and not invalid_post_learn
    full=out/'assigned_zone_full_97s.mp4';shutil.copy2(render_dir/'preview.mp4',full)
    clips=[]
    for start,duration,name in [(0,12,'assigned_zone_early_0_12s.mp4'),(35,25,'assigned_zone_first_return_35_60s.mp4')]:
        path=out/name;cmd=['ffmpeg','-v','error','-n','-ss',str(start),'-i',str(full),'-t',str(duration),
                           '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',str(path)]
        subprocess.run(cmd,check=True);clips.append((path,cmd))
    metadata={}
    for path in [full,*[p for p,_ in clips]]:
        probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                              'stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration','-of','json',str(path)],
                             check=True,text=True,capture_output=True)
        metadata[path.name]=json.loads(probe.stdout)['streams'][0]
    inputs=[v5_path,fusion_path,root/'zone_tactile_v2/report.json',root/'tactile_visual_fusion_v3/preview.mp4',
            Path(__file__),replay,Path(__file__).with_name('zone_assignment.py'),
            Path(__file__).with_name('task_state_labels.py'),Path(__file__).with_name('logistics_cycle.py')]
    outputs=[full,*[p for p,_ in clips]]
    report=dict(status='DONE',policy=POLICY,records=dict(total=970,excluded=0),
                assigned_zone_counts=assigned_counts,unknown_assigned=assigned_counts.get('UNKNOWN',0),
                task_state_counts=rendered['task_state_counts'],task_segments=len(rendered['task_segments']),
                first_learning=learning,switches=switches,invalid_post_learn_switches=invalid_post_learn,
                outputs={p.name:dict(path=str(p),sha256=sha256(p)) for p in outputs},video_metadata=metadata,
                commands=[dict(command=' '.join(replay_cmd),exit_code=0)]+[dict(command=' '.join(c),exit_code=0) for _,c in clips],
                provenance=[dict(path=str(p),sha256=sha256(p)) for p in inputs],
                limitations=['Assigned zone is an operational task/point policy, not calibrated visual zone ground truth.',
                             'Frozen CPU replay only; raw fusion, release, lift, and hardware authority are unchanged.'])
    (out/'execution-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (out/'zone-switches.json').write_text(json.dumps(switches,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
