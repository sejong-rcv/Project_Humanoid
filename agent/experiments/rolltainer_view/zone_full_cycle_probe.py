"""One complete transport replay with reference reacquisition and disposable TAP state.

No hand-selected tracker start times, inherited zone labels, or robot commands.
"""
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import zone_reference_probe as reference_tools
from zone_reacquire_state import ZoneState

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'zone_full_cycle_relaxed_v1'
TRACK_MIN_INLIERS=3
TRACK_MIN_RATIO=.10
START,END=955,1768
FRAMES=list(range(START,END+1,3))
REFERENCE_REPORT=ROOT/'zone_reference_multi_v1/report.json'


def prepare():
    reference_tools.FRAMES=FRAMES
    reference_tools.REFERENCES=json.loads(REFERENCE_REPORT.read_text())['references']
    reference_tools.OUT=reference_tools.BODY_ROOT
    reference_tools.prepare()


def run():
    import torch
    sys.path.insert(0,str(ROOT/'tapnet'))
    from tapnet.torch import tapir_model
    OUT.mkdir(exist_ok=True)
    baseline=json.loads(REFERENCE_REPORT.read_text())
    matches={r['frame']:r for r in baseline['frames']}
    assert all(r['frame']<START for r in baseline['references'])
    grasp={r['frame']:r for r in json.loads((ROOT/'byte_band_release_v1/report.json').read_text())['frames']}
    model=tapir_model.TAPIR(pyramid_level=1,use_casual_conv=True)
    checkpoint=ROOT/'causal_bootstapir_checkpoint.pt'
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model=model.cuda().eval()
    torch.set_grad_enabled(False)
    cap=cv2.VideoCapture(str(reference_tools.VIDEO))
    writer=cv2.VideoWriter(str(OUT/'full_cycle_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,480))
    assert cap.isOpened() and writer.isOpened()
    state=ZoneState(retire_after=10)
    tracker=None
    records=[]; events=[]

    def tensor(bgr):
        rgb=cv2.cvtColor(cv2.resize(bgr,(256,256)),cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb.copy()).cuda().float()[None,None]/255*2-1

    def initialize(inp,points,frame,zone,reference_frame):
        query=np.zeros((1,len(points),3),np.float32)
        query[0,:,1]=points[:,1]*256/480
        query[0,:,2]=points[:,0]*256/640
        features=model.get_feature_grids(inp,is_training=False)
        queries=model.get_query_features(inp,is_training=False,query_points=torch.from_numpy(query).cuda(),feature_grids=features)
        context=model.construct_initial_causal_state(len(points),len(queries.resolutions)-1)
        for layer in context:
            for key,value in layer.items():
                layer[key]=value.cuda()
        return dict(points=points,queries=queries,context=context,source_frame=frame,source_zone=zone,reference_frame=reference_frame)

    for frame in FRAMES:
        bgr=reference_tools.read_frame(cap,frame)
        inp=tensor(bgr)
        match=matches.get(frame)
        raw=match['raw_zone'] if match else None
        body=np.load(reference_tools.BODY_ROOT/f'{frame:05d}_body.npz')['body']
        masks=np.load(ROOT/'byte_band_point_masks_v1'/f'{frame:05d}.npz')
        excluded=cv2.dilate((body|masks['exclude_box']).astype(np.uint8),np.ones((21,21),np.uint8)).astype(bool)
        xy=np.empty((0,2)); usable=np.zeros(0,bool); model_visible=np.zeros(0,bool)
        quality=dict(accepted=False,count=0,ratio=0.,area=0.,indices=[])
        source_before=tracker['source_frame'] if tracker is not None else None
        generation_before=state.generation
        if tracker is not None:
            features=model.get_feature_grids(inp,is_training=False)
            pred=model.estimate_trajectories(inp.shape[-3:-1],is_training=False,feature_grids=features,
                query_features=tracker['queries'],query_points_in_video=None,query_chunk_size=64,
                causal_context=tracker['context'],get_causal_context=True)
            tracker['context']=pred['causal_context']
            xy=pred['tracks'][-1][0,:,0].cpu().numpy()*[640/256,480/256]
            score=((1-torch.sigmoid(pred['occlusion'][-1]))*(1-torch.sigmoid(pred['expected_dist'][-1])))[0,:,0].cpu().numpy()
            model_visible=(score>.5)&(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<480)
            pix=np.rint(xy).astype(int)
            pix[:,0]=np.clip(pix[:,0],0,639); pix[:,1]=np.clip(pix[:,1],0,479)
            usable=model_visible&(xy[:,0]>=180)&(xy[:,0]<500)&(xy[:,1]>=60)&(xy[:,1]<380)&~excluded[pix[:,1],pix[:,0]]
            quality=reference_tools.verify_geometry(tracker['points'][usable],xy[usable],
                min_inliers=TRACK_MIN_INLIERS,min_ratio=TRACK_MIN_RATIO)
        before=dict(source_frame=source_before,generation=generation_before,model_visible=int(model_visible.sum()),
                    usable=int(usable.sum()),quality=quality)
        decision=state.step(reference=raw,tracking_ok=quality['accepted'])
        if decision['action']=='RETIRE':
            tracker=None  # Discard both query features and causal state; cannot resurrect.
        if decision['action'] in ('ACQUIRE','REACQUIRE'):
            assert match is not None and raw==decision['zone']
            evidence=match['matching'][raw]
            points=np.array([p['current'] for p in evidence['pairs']],np.float32)
            tracker=initialize(inp,points,frame,raw,evidence['reference_frame'])
            xy=points.copy(); usable=np.ones(len(points),bool)
        if decision['action']:
            event=dict(frame=frame,seconds=frame/30,**decision,old_tracker=before,
                       new_source_frame=tracker['source_frame'] if tracker else None)
            events.append(event)
            print('EVENT',frame/30,decision['action'],decision['zone'],'generation',state.generation,flush=True)
        r=dict(frame=frame,seconds=frame/30,**decision,reference_zone=raw,reference_scores=match['scores'] if match else None,
               track_before_decision=before,tracker_source_frame=tracker['source_frame'] if tracker else None,
               tracker_reference_frame=tracker['reference_frame'] if tracker else None,xy=xy.tolist(),usable=usable.tolist(),
               release=grasp[frame]['release'],held_id=grasp[frame]['held_id'],task_done=False)
        records.append(r)
        image=bgr.copy()
        hand=masks['hands']
        image[hand]=(.7*image[hand]+.3*np.array([150,40,255])).astype(np.uint8)
        if tracker is not None:
            color=(0,230,100) if decision['zone']=='ROLLTAINER' else ((255,210,0) if decision['zone']=='PALLET' else (130,130,130))
            for point,valid in zip(xy,usable):
                if valid:
                    cv2.circle(image,tuple(np.rint(point).astype(int)),3,color,-1)
        cv2.rectangle(image,(0,0),(640,58),(0,0,0),-1)
        cv2.putText(image,f'{frame/30:.2f}s | CURRENT: {decision["zone"]} | {decision["action"] or ""}',(6,17),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
        cv2.putText(image,f'Memory: {decision["last_confirmed"]} (not current evidence) | tracker #{state.generation}',(6,35),cv2.FONT_HERSHEY_SIMPLEX,.40,(210,210,210),1)
        cv2.putText(image,f'Reference: {raw or "not sampled"} | usable points: {int(usable.sum()) if tracker else 0}',(6,51),cv2.FONT_HERSHEY_SIMPLEX,.40,(210,210,210),1)
        if r['release']['event']:
            cv2.putText(image,'VISUAL RELEASE; ZONE OBSERVER ONLY - NOT SUCCESS',(5,452),cv2.FONT_HERSHEY_SIMPLEX,.40,(0,255,255),1)
        writer.write(image)
        if (frame-START)%15==0 or decision['action'] or r['release']['event']:
            cv2.imwrite(str(OUT/f'{frame:05d}.jpg'),image)
    cap.release();writer.release()
    report=dict(authority='NONE',task_done=False,prototype=True,scope='Complete second transport cycle, 31.83--58.93 s, continuous 10Hz evaluation',
                references=baseline['references'],reference_semantics='Assistant provisional manual labels, same video first-cycle enrollment',
                causal=True,reference_matching_hz=2,tracking_hz=10,retire_after_failed_samples=10,
                tracking_thresholds=dict(min_inliers=TRACK_MIN_INLIERS,min_ratio=TRACK_MIN_RATIO,
                    min_hull_area=1800,min_axis_span=45,visibility_score=.5,three_pair_model='similarity'),
                reference_thresholds=baseline['thresholds'],
                automatic_keyframe_expansion=False,automatic_reacquisition=True,
                memory_policy='Fixed registered keyframes survive; dynamic point state discarded on retirement; immediate UNKNOWN without current evidence',
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                reference_report_sha256=hashlib.sha256(REFERENCE_REPORT.read_bytes()).hexdigest(),
                events=events,frames=records)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',len(records),'release',[(r['seconds'],r['zone']) for r in records if r['release']['event']],flush=True)


if __name__=='__main__':
    if '--prepare' in sys.argv:
        prepare()
    elif '--run' in sys.argv:
        run()
    else:
        raise SystemExit('Choose --prepare or --run')
