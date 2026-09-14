"""Render operational transport inferred from causal background evidence."""
import argparse
from collections import Counter
import hashlib,json
from pathlib import Path
import shutil,subprocess,sys

from logistics_cycle import CycleObserver


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--baseline-report',type=Path,help='Optional prior report used only for count comparison');ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();root=a.data_root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    v5p=root/'logistics_cycle_v5/report.json';fp=root/'tactile_visual_fusion_v3/report.json'
    v5=json.loads(v5p.read_text());fusion=json.loads(fp.read_text())
    total=len(v5['frames']);assert total and total==len(fusion['frames'])
    observer=CycleObserver();records=[]
    for frozen,raw in zip(v5['frames'],fusion['frames']):
        assert frozen['frame']==raw['frame'];target=raw.get('target_id')
        visible=any(c.get('id')==target and c.get('fresh') for c in (raw.get('visual') or {}).get('candidates',[]))
        row=dict(seconds=frozen['image_receive_time_s'],event=raw.get('event'),target_id=target,state=raw.get('state'),
                 poses=(frozen.get('pose_alignment') or {}).get('poses'),target_visible=visible,hold_supported=frozen.get('hold_supported',False),
                 near_box=frozen.get('near_box',False),background_tracking=frozen.get('background_tracking') or {},
                 current_zone=frozen.get('current_zone','UNKNOWN'),transport_motion=frozen.get('transport_motion'),
                 destination_tracking=frozen.get('destination_tracking'),lift_evidence=frozen.get('lift_evidence'))
        records.append(dict(frozen,**observer.step(row)))
    corrected=dict(v5,frames=records,phase_counts=dict(Counter(x['phase'] for x in records)),raw_observer_preserved=True)
    corrected_path=out/'corrected_observer_report.json';corrected_path.write_text(json.dumps(corrected,ensure_ascii=False,indent=2))
    render=out/'render';replay=Path(__file__).with_name('task_state_replay.py')
    cmd=[sys.executable,str(replay),'--out',str(render),'--source-report',str(corrected_path),'--data-root',str(root),
         '--assigned-zone-policy','--motion-transport-inference'];subprocess.run(cmd,check=True)
    report=json.loads((render/'report.json').read_text());frames=report['frames'];assert len(frames)==total
    assigned=dict(Counter(x['observed_zone'] for x in frames));assert assigned.get('UNKNOWN',0)==0
    triggers=[dict(frame=x['frame'],video_seconds=x['video_seconds'],trigger_source=x['trigger_source'],raw_phase=x['raw_phase'],
                   operational_phase=x['operational_phase'],motion=x['background_motion'],pallet_usable_points=x['pallet_usable_points'],
                   initial_pallet_points=x['initial_pallet_points'],rolltainer_bank_present=x['rolltainer_score'] is not None)
              for x in frames if x.get('transport_trigger_now')]
    baseline=json.loads(a.baseline_report.read_text()) if a.baseline_report else None
    full=out/('motion_transport_full_97s.mp4' if total==970 else 'motion_transport_full.mp4');shutil.copy2(render/'preview.mp4',full)
    outputs=[full];commands=[dict(command=' '.join(cmd),exit_code=0)]
    duration=max(float(x.get('video_seconds',0)) for x in frames)+.1
    if duration>7:
        clip=out/('motion_transport_early_7_18s.mp4' if total==970 else 'motion_transport_early.mp4')
        ff=['ffmpeg','-v','error','-n','-ss','7','-i',str(full),'-t',str(min(11,duration-7)),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',str(clip)];subprocess.run(ff,check=True)
        outputs.append(clip);commands.append(dict(command=' '.join(ff),exit_code=0))
    metadata={}
    for p in outputs:
        q=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration','-of','json',str(p)],check=True,text=True,capture_output=True)
        metadata[p.name]=json.loads(q.stdout)['streams'][0]
    inputs=[v5p,fp,root/'zone_tactile_v2/report.json',root/'tactile_visual_fusion_v3/preview.mp4',Path(__file__),replay,
            Path(__file__).with_name('background_motion.py'),Path(__file__).with_name('task_transport_inference.py')]
    result=dict(status='DONE',records=dict(total=total,excluded=0),assigned_zone_counts=assigned,
                old_task_state_counts=(baseline or {}).get('task_state_counts'),new_task_state_counts=report['task_state_counts'],
                task_segments=len(report['task_segments']),first_transport_trigger=triggers[0] if triggers else None,transport_triggers=triggers,
                operational_transport_records=sum(bool(x.get('inferred_transport')) for x in frames),
                outputs={p.name:dict(path=str(p),sha256=sha(p)) for p in outputs},video_metadata=metadata,
                commands=commands,
                provenance=[dict(path=str(p),sha256=sha(p)) for p in inputs],
                limitations=['Magnitude-only adjacent-frame background evidence has no direction, angle, integration, or calibration.',
                             'Operational transport is a task label; raw lift, transport, release and hardware authority remain unchanged.'])
    (out/'execution-report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
