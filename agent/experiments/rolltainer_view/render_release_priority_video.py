"""Render release-priority task labels and audit their precedence over transport."""
import argparse,hashlib,json
from pathlib import Path
import shutil,subprocess,sys


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--zone-baseline',type=Path,required=True);ap.add_argument('--motion-baseline',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);base=out/'base'
    renderer=Path(__file__).with_name('render_motion_transport_video.py')
    cmd=[sys.executable,str(renderer),'--data-root',str(a.data_root.resolve()),'--baseline-report',str(a.zone_baseline.resolve()),'--out',str(base)]
    subprocess.run(cmd,check=True)
    report=json.loads((base/'render/report.json').read_text());base_execution=json.loads((base/'execution-report.json').read_text());old=json.loads(a.motion_baseline.read_text());frames=report['frames'];assert len(frames)==len(old['frames'])==970
    priority=[x for x in frames if x.get('release_priority_active')]
    recovered=[x for x in frames if x.get('release_priority_source')=='RECOVERED_VISUAL_SEPARATION']
    starts=[];was_active=False
    for row in frames:
        active=bool(row.get('release_priority_active'))
        if active and not was_active:
            starts.append(dict(frame=row['frame'],video_seconds=row['video_seconds'],source=row.get('release_priority_source'),historical_target=row.get('historical_grasp_target'),recovered_visual_seconds=row.get('recovered_visual_seconds')))
        was_active=active
    contradictions=[x['frame'] for x in frames if x.get('release_priority_active') and x.get('task_state')=='TRANSPORT']
    conflicts=[]
    for before,after in zip(old['frames'],frames):
        if after.get('release_priority_active') and not after.get('rolltainer_enrolled') and before.get('task_state')=='TRANSPORT':
            conflicts.append(dict(frame=after['frame'],video_seconds=after['video_seconds'],old_task_state=before['task_state'],new_task_state=after['task_state'],source=after['release_priority_source']))
    assert recovered and not contradictions
    full=out/'release_priority_full_97s.mp4';shutil.copy2(base/'motion_transport_full_97s.mp4',full)
    clip=out/'release_priority_early_7_20s.mp4';ff=['ffmpeg','-v','error','-n','-ss','7','-i',str(full),'-t','13','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',str(clip)];subprocess.run(ff,check=True)
    raw=json.loads((base/'corrected_observer_report.json').read_text())['frames'];raw_fields=['phase','lift_status','lift_confirmed','release_confirmed_candidate','release_assessment','task_done','authority','review_status'];raw_mismatch=[]
    for x,y in zip(raw,frames):
        if any(x.get(k)!=y.get(k) for k in raw_fields) or x.get('phase')!=y.get('raw_phase'):raw_mismatch.append(x['frame'])
    assert not raw_mismatch
    metadata={}
    for p in [full,clip]:
        q=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration','-of','json',str(p)],check=True,text=True,capture_output=True);metadata[p.name]=json.loads(q.stdout)['streams'][0]
    result=dict(status='DONE',records=dict(total=970,excluded=0),first_recovered_visual_release=dict(frame=recovered[0]['frame'],video_seconds=recovered[0]['video_seconds'],source=recovered[0]['release_priority_source'],historical_target=recovered[0]['historical_grasp_target'],recovered_visual_seconds=recovered[0]['recovered_visual_seconds']),
                release_priority_records=len(priority),recovered_visual_records=len(recovered),release_priority_starts=starts,before_rolltainer_conflicts_resolved=conflicts,
                release_transport_contradictions=contradictions,old_task_state_counts=old['task_state_counts'],task_state_counts=report['task_state_counts'],assigned_zone_counts=report['assigned_zone_counts'],first_transport_trigger=base_execution.get('first_transport_trigger'),raw_field_mismatches=raw_mismatch,
                outputs={p.name:dict(path=str(p),sha256=sha(p)) for p in [full,clip]},video_metadata=metadata,
                commands=[dict(command=' '.join(cmd),exit_code=0),dict(command=' '.join(ff),exit_code=0)],
                provenance=[dict(path=str(p),sha256=sha(p)) for p in [Path(__file__),renderer,Path(__file__).with_name('task_transport_inference.py'),Path(__file__).with_name('task_state_replay.py')]],
                limitations=['Recovered visual separation is an operational release candidate, not tactile or physical release confirmation.'])
    (out/'execution-report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
