"""Render and audit ordered operational task cycles over a compatible frozen replay."""
import argparse,hashlib,json,shutil,subprocess,sys
from collections import Counter
from pathlib import Path

ORDER=['CHECK_GRASP','TRANSPORT','CHECK_RELEASE','RETURN_HOME','APPROACH']
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--zone-baseline',type=Path,help='Optional prior zone report used only for count comparison');ap.add_argument('--release-baseline',type=Path,help='Optional prior release report used only for count comparison');ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);base=out/'base'
    renderer=Path(__file__).with_name('render_motion_transport_video.py')
    cmd=[sys.executable,str(renderer),'--data-root',str(a.data_root.resolve()),'--out',str(base)]
    if a.zone_baseline:cmd[4:4]=['--baseline-report',str(a.zone_baseline.resolve())]
    subprocess.run(cmd,check=True)
    report=json.loads((base/'render/report.json').read_text());previous=json.loads(a.release_baseline.read_text()) if a.release_baseline else None;frames=report['frames'];total=len(frames);assert total
    cycles=[];forbidden=[]
    for cycle_id in sorted({x.get('cycle_id') for x in frames if x.get('cycle_id') is not None}):
        rows=[x for x in frames if x.get('cycle_id')==cycle_id];segments=[]
        for row in rows:
            stage=row.get('operational_stage')
            if stage and (not segments or segments[-1]['stage']!=stage):
                segments.append(dict(stage=stage,start_frame=row['frame'],start_seconds=row['video_seconds']))
            if stage:segments[-1]['end_seconds']=row['video_seconds']+.1
        indices=[ORDER.index(s['stage']) for s in segments if s['stage'] in ORDER]
        for before,after in zip(segments,segments[1:]):
            if before['stage'] in ORDER and after['stage'] in ORDER and ORDER.index(after['stage'])<ORDER.index(before['stage']):
                forbidden.append(dict(cycle_id=cycle_id,before=before,after=after))
        cycles.append(dict(cycle_id=cycle_id,segments=segments,completed=all(stage in [x['stage'] for x in segments] for stage in ORDER)))
    contradictions=[x['frame'] for x in frames if x.get('release_priority_active') and x.get('operational_stage')!='CHECK_RELEASE']
    unknown=[x['frame'] for x in frames if x.get('observed_zone')=='UNKNOWN']
    raw=json.loads((base/'corrected_observer_report.json').read_text())['frames'];raw_fields=['phase','lift_status','lift_confirmed','release_confirmed_candidate','release_assessment','task_done','authority','review_status'];raw_mismatch=[]
    for x,y in zip(raw,frames):
        if any(x.get(k)!=y.get(k) for k in raw_fields) or x.get('phase')!=y.get('raw_phase'):raw_mismatch.append(x['frame'])
    assert not forbidden and not contradictions and not unknown and not raw_mismatch
    motion_name='motion_transport_full_97s.mp4' if total==970 else 'motion_transport_full.mp4'
    full=out/('cycle_sequence_full_97s.mp4' if total==970 else 'cycle_sequence_full.mp4');shutil.copy2(base/motion_name,full)
    outputs=[full];commands=[dict(command=' '.join(cmd),exit_code=0)]
    duration=max(float(x.get('video_seconds',0)) for x in frames)+.1
    if duration>14:
        clip=out/('cycle_sequence_first_14_25s.mp4' if total==970 else 'cycle_sequence_first_14s.mp4')
        ff=['ffmpeg','-v','error','-n','-ss','14','-i',str(full),'-t',str(min(11,duration-14)),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',str(clip)];subprocess.run(ff,check=True)
        outputs.append(clip);commands.append(dict(command=' '.join(ff),exit_code=0))
    metadata={}
    for p in outputs:
        q=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration','-of','json',str(p)],check=True,text=True,capture_output=True)
        metadata[p.name]=json.loads(q.stdout)['streams'][0]
    result=dict(status='DONE',records=dict(total=total,excluded=0),task_state_counts=report['task_state_counts'],previous_task_state_counts=(previous or {}).get('task_state_counts'),assigned_zone_counts=report['assigned_zone_counts'],
        operational_stage_counts=dict(Counter(x.get('operational_stage') or 'NONE' for x in frames)),cycles=cycles,completed_cycles=sum(x['completed'] for x in cycles),
        first_chain=cycles[0] if cycles else None,second_chain=cycles[1] if len(cycles)>1 else None,forbidden_back_transitions=forbidden,release_stage_contradictions=contradictions,unknown_assigned_zone_frames=unknown,raw_field_mismatches=raw_mismatch,
        outputs={p.name:dict(path=str(p),sha256=sha(p)) for p in outputs},video_metadata=metadata,
        commands=commands,
        provenance=[dict(path=str(p),sha256=sha(p)) for p in [Path(__file__),renderer,Path(__file__).with_name('task_transport_inference.py'),Path(__file__).with_name('task_state_labels.py'),Path(__file__).with_name('task_state_replay.py')]],
        limitations=['Operational stages are causal task labels; raw lift and release confirmation and hardware authority remain unchanged.','A cycle that reaches the recording cutoff may remain incomplete.'])
    (out/'execution-report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
